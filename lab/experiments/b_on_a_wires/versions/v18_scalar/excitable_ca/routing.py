"""Wave transistor: a configuration CA sets A's baseline wires from terminal beacons during a
warmup; a run CA then reshapes A's channel live while the signals travel.

Physics (local, periodic 2D torus; every cell runs the same rules):
  1. Configuration (warmup_steps): P, A, B and S each fire a held beacon on their own fixed
     channel over a bright isotropic medium; the configuration CA builds h_cfg, read once into
     A's baseline conductances and leak (theta). Port geometry lives in that baseline.
  2. Run (route_steps): soft resistive potential on A's learned field; B floods on the bright
     default medium as a global CA cue (separate channel — no wave collision). P/S are readout
     windows on A's channel only (no run-time markers). Binary fire/silent is decided only at
     ports (OutputDecoder) — the bulk has no spike cliff.

Task: P fires iff A AND NOT B. Train and held-out use active cases (10, 11) only — 00/01 dropped.
Layouts can be fixed, jittered, random, or curriculum (fixed → random).
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import time
import uuid
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .media import ExcitableMediaSimulator, InputEncoder
from .model import (
    HiddenCA,
    OutputDecoder,
    crop_port,
)

HELDOUT_SEED = 20261204
HELDOUT_N = 128  # 32 layouts x 4 cases when layouts are random

# Targets as a function of (A, B) bits: the wave switch. A is the signal, B the control. P (the
# output) fires iff A fires and B does not; when B fires, A's signal is routed to the sink S.
LOGIC_TARGETS: Dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
    "transistor": lambda a, b: ((a > 0.5) & (b < 0.5)).to(torch.float32),
}
SINK_TARGET: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = (
    lambda a, b: ((a > 0.5) & (b > 0.5)).to(torch.float32)
)


def gene_code(blob: Dict[str, object]) -> str:
    """Stable short hash of model weights."""
    digest = hashlib.sha1()
    sd = blob.get("state_dict", {})
    if not isinstance(sd, dict):
        return "--------"
    wrote = False
    for key in sorted(sd):
        val = sd[key]
        if torch.is_tensor(val):
            digest.update(key.encode())
            digest.update(val.detach().cpu().contiguous().numpy().tobytes())
            wrote = True
    if not wrote:
        return "--------"
    return "WG-" + digest.hexdigest()[:6].upper()


def gene_code_of_file(path: str) -> str:
    """Read or compute the weight hash for a checkpoint file."""
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location="cpu")
    except Exception:
        return "--------"
    if isinstance(blob, dict):
        cached = blob.get("gene_code")
        if isinstance(cached, str) and cached:
            return cached
        if "state_dict" in blob:
            return gene_code(blob)
        return gene_code({"state_dict": blob})
    return "--------"


def checkpoint_id_of_file(path: str) -> str:
    """ID for a checkpoint. Training files are `{run}-{step}`; every file gets one."""
    name = os.path.basename(path)
    match = re.search(r"route_([A-Za-z0-9]+)_gen(\d+)_", name)
    if match:
        return f"{match.group(1)}-{int(match.group(2))}"
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location="cpu")
    except Exception:
        return ""
    if isinstance(blob, dict):
        for key in ("checkpoint_id", "gene_code"):
            cached = blob.get(key)
            if isinstance(cached, str) and cached and cached not in ("--------", "—"):
                return cached
        if "state_dict" in blob:
            return gene_code(blob)
        return gene_code({"state_dict": blob})
    return ""


ARCH = "config_plus_run_ca_sink_resistive_v14"
ARCH_LEAN = "config_plus_run_ca_sink_resistive_v16"  # ARCH without CA decay and/or run-time theta
ARCH_SHARED = "config_plus_run_ca_sink_shared_v17"  # B also flows on A's learned medium (own channel)
ARCH_SCALAR = "config_plus_run_ca_sink_scalar_v18"  # one receiver gain per cell, fixed uniform leak theta
TASK = "transistor"
BEACON_ROLES = ("P", "A", "B", "S")  # warmup beacon channels (configuration network input)
CHANNELS = ("A", "B")                # run channels: signal + control (ports live in a_base)


class WaveguideRouter(nn.Module):
    """Wave switch on a soft resistive medium: config CA lays wires from beacons, run CA modulates
    them live. B decides whether A's potential is routed to P or to the sink S.

    Episode (local, periodic 2D torus; every cell runs the same rules):
      1. Configuration (warmup_steps): held P/A/B/S beacons on bright default_g; config_ca builds
         h_cfg; heads read baseline wires (a_base, theta_base). That baseline owns port geometry.
      2. Run (route_steps): A on the learned field; B floods on bright default_g as a CA cue.
         Run CA inputs are A and B only. P and S read A's channel at layout port windows.

    Fresh models: cfg_g_head biased to mid a_init_g (leaky arrival, not a flood); B/beacons use bright default_g.

    Task: P fires iff A AND NOT B; S fires iff A AND B.
    """

    def __init__(
        self,
        *,
        hidden_dim: int = 16,
        mlp_dim: int = 64,
        warmup_steps: int = 128,
        route_steps: int = 96,
        pulse_radius: int = 1,
        g_max: float = 0.78,
        theta_min: float = 0.35,
        theta_max: float = 0.90,
        default_g: float = 0.65,  # bright isotropic: beacons + B flood
        a_init_g: float = 0.40,   # mid cfg_g_head prior: cold-start arrival without full flood
        default_theta: float = 0.50,
        event_threshold: float = 0.05,  # soft peaks on long wires are O(0.05–0.15); threshold only at ports
        # Decoder constants scale with event_threshold (OutputDecoder's 8/12/16 assume a 0.5 threshold).
        # Blunter soft maxes hide one-tick spikes that the hard-peak score counts as firing.
        decoder_logit_scale: float = 80.0,
        decoder_temporal_beta: float = 120.0,
        decoder_spatial_beta: float = 160.0,
        ca_residual_scale: float = 0.1,
        final_sharpness: float = 12.0,
        use_checkpoint: bool = True,
        decay: bool = True,
        run_theta: bool = True,
        b_shared: bool = False,
        scalar_g: bool = False,
        theta_fixed: float = 0.35,
        readout_start_frac: float = 0.0,
        readout_speed: float = 0.0,
        readout_margin: int = 4,
        readout_min_window: int = 10,
        hill_n: float = 1.0,  # medium response exponent in every phase and channel; 2 = bistable
    ):
        super().__init__()
        self.logic = TASK
        self.hidden_dim = int(hidden_dim)
        self.mlp_dim = int(mlp_dim)
        self.warmup_steps = int(warmup_steps)
        self.route_steps = int(route_steps)
        self.pulse_radius = int(pulse_radius)
        self.g_max = float(g_max)
        self.theta_min = float(theta_min)
        self.theta_max = float(theta_max)
        self.default_g = float(default_g)
        self.a_init_g = float(a_init_g)
        self.default_theta = float(default_theta)
        self.event_threshold = float(event_threshold)
        self.decoder_logit_scale = float(decoder_logit_scale)
        self.decoder_temporal_beta = float(decoder_temporal_beta)
        self.decoder_spatial_beta = float(decoder_spatial_beta)
        self.ca_residual_scale = float(ca_residual_scale)
        self.final_sharpness = float(final_sharpness)
        self.use_checkpoint = bool(use_checkpoint)
        self.decay = bool(decay)
        self.run_theta = bool(run_theta)
        self.b_shared = bool(b_shared)
        # scalar_g: each cell has one gain g(x) on all four inputs, I(x) = g(x) * sum_d u(x+d), and every cell
        # leaks with the same constant theta_fixed. g and theta would be redundant here (only (1+theta)/g matters).
        self.scalar_g = bool(scalar_g)
        self.theta_fixed = float(theta_fixed)
        # P and S are read only from run tick round(readout_start_frac * T) on (0 = whole run), so a port has
        # to still be on late in the episode, not just pulse once.
        self.readout_start_frac = float(readout_start_frac)
        # readout_speed > 0: per-layout deadline instead. Each port is scored from
        # ceil(path / readout_speed) + readout_margin (path = A -> B -> that port, grid steps), capped so at least
        # readout_min_window ticks remain. The port that should fire must stay on for the whole window (soft min);
        # the other must stay off (soft max).
        self.readout_speed = float(readout_speed)
        self.readout_margin = int(readout_margin)
        self.readout_min_window = int(readout_min_window)
        self.hill_n = float(hill_n)
        if self.scalar_g and self.run_theta:
            raise ValueError("scalar_g uses a fixed theta; set run_theta=False")
        self.n_g = n_g = 1 if self.scalar_g else 4
        # Training-only: exponent of the conductance cost mean((g/g_max)^gamma) tracked over the run (None = off).
        self.g_cost_gamma: Optional[float] = None
        # Training-only: track the run CA's mean |logit shift| from the configured baseline over the run.
        self.track_run_mod = False
        # Training-only: track mean |u(t+1) - u(t)| over cells and both channels from each episode's first deadline.
        self.track_settle = False
        # Training-only: track dissipated power mean((1 + theta) * u) over cells, both channels and run ticks.
        self.track_energy = False

        self.media = ExcitableMediaSimulator(sharpness=self.final_sharpness)
        self.media.hill_n = self.hill_n
        # cfg bias tracks A's mid prior, not B's bright flood medium.
        self.default_logit = float(torch.logit(torch.tensor(self.a_init_g / self.g_max)))
        frac = (self.default_theta - self.theta_min) / (self.theta_max - self.theta_min)
        self.default_theta_logit = float(torch.logit(torch.tensor(frac)))

        # Network 1: configuration CA (warmup, beacons) and A's baseline-wire heads.
        # Non-zero mlp2 so held beacons imprint h_cfg on a fresh model (warmup actually writes).
        self.config_ca = HiddenCA(
            n_in=len(BEACON_ROLES), hidden_dim=self.hidden_dim, mlp_dim=self.mlp_dim,
            residual_scale=self.ca_residual_scale,
            zero_init_output=False,
            learn_decay=self.decay,
        )
        self.cfg_g_head = nn.Conv2d(self.hidden_dim, n_g, kernel_size=1)
        with torch.no_grad():
            self.cfg_g_head.bias.fill_(self.default_logit)
        if not self.scalar_g:
            self.cfg_theta_head = nn.Conv2d(self.hidden_dim, 1, kernel_size=1)
            with torch.no_grad():
                self.cfg_theta_head.bias.fill_(self.default_theta_logit)

        # Network 2: run CA (the single-CA design) and its heads, added to the baseline.
        self.ca = HiddenCA(
            n_in=len(CHANNELS), hidden_dim=self.hidden_dim, mlp_dim=self.mlp_dim,
            residual_scale=self.ca_residual_scale,
            learn_decay=self.decay,
        )
        self.g_head = nn.Conv2d(self.hidden_dim, n_g, kernel_size=1)
        with torch.no_grad():
            self.g_head.bias.zero_()
        # Without run_theta, A's threshold is the configured baseline for the whole run.
        if self.run_theta:
            self.theta_head = nn.Conv2d(self.hidden_dim, 1, kernel_size=1)
            with torch.no_grad():
                self.theta_head.bias.zero_()

        self.decoder = OutputDecoder(
            eval_start_frac=0.0,
            event_threshold=self.event_threshold,
            spatial_beta=self.decoder_spatial_beta,
            temporal_beta=self.decoder_temporal_beta,
            logit_scale=self.decoder_logit_scale,
        )
        self.eval_start_frac = 0.0
        self.unroll_steps = self.route_steps
        self._weights_loaded = False

    def spec(self) -> Dict[str, object]:
        return {
            "task": TASK,
            "arch": ARCH_SCALAR if self.scalar_g else (
                ARCH_SHARED if self.b_shared else (ARCH if (self.decay and self.run_theta) else ARCH_LEAN)),
            "beacons": list(BEACON_ROLES),
            "channels": list(CHANNELS),
            "hidden_dim": self.hidden_dim,
            "mlp_dim": self.mlp_dim,
            "warmup_steps": self.warmup_steps,
            "route_steps": self.route_steps,
            "pulse_radius": self.pulse_radius,
            "g_max": self.g_max,
            "theta_min": self.theta_min,
            "theta_max": self.theta_max,
            "default_g": self.default_g,
            "a_init_g": self.a_init_g,
            "default_theta": self.default_theta,
            "event_threshold": self.event_threshold,
            "decoder_logit_scale": self.decoder_logit_scale,
            "decoder_temporal_beta": self.decoder_temporal_beta,
            "decoder_spatial_beta": self.decoder_spatial_beta,
            "ca_residual_scale": self.ca_residual_scale,
            "final_sharpness": self.final_sharpness,
            "decay": self.decay,
            "run_theta": self.run_theta,
            "b_shared": self.b_shared,
            "scalar_g": self.scalar_g,
            "theta_fixed": self.theta_fixed,
            "readout_start_frac": self.readout_start_frac,
            "readout_speed": self.readout_speed,
            "readout_margin": self.readout_margin,
            "readout_min_window": self.readout_min_window,
            "hill_n": self.hill_n,
        }

    def set_medium(self, hill_n: float, g_max: float, default_g: float) -> None:
        """Response exponent, top of A's conductance range, and the beacon medium's conductance.

        Does not rebias cfg heads and does not freeze the run g_head — logits keep their meaning
        relative to the previous g_max until the optimizer moves them.
        """
        self.hill_n = float(hill_n)
        self.media.hill_n = self.hill_n
        self.g_max = float(g_max)
        self.default_g = float(default_g)

    def set_sharpness(self, value: Optional[float] = None) -> None:
        """Medium sharpness for experiments; None restores final_sharpness."""
        self.media.set_sharpness(self.final_sharpness if value is None else float(value))

    def set_default_g(self, value: float, *, rebias_cfg: bool = False) -> None:
        """Set the bright isotropic medium used by beacons and run-time B.

        Does not touch cfg_g_head: A's prior stays at a_init_g. rebias_cfg is ignored (kept for
        call-site compatibility).
        """
        del rebias_cfg
        g = float(min(max(value, 1e-4), self.g_max - 1e-4))
        self.default_g = g

    def set_a_init_g(self, value: float, *, rebias_cfg: bool = True) -> None:
        """Set A's cfg_g_head prior (isotropic A floor; independent of B's default_g)."""
        g = float(min(max(value, 1e-4), self.g_max - 1e-4))
        self.a_init_g = g
        self.default_logit = float(torch.logit(torch.tensor(g / self.g_max)))
        if rebias_cfg:
            with torch.no_grad():
                self.cfg_g_head.bias.fill_(self.default_logit)

    def baseline(self, h_cfg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """A's baseline wires from the configuration state: a_base (B, 1, 4, H, W), theta_base logit (B, 1, H, W)."""
        B, _, H, W = h_cfg.shape
        a_base = self.cfg_g_head(h_cfg).view(B, 1, self.n_g, H, W)
        if self.scalar_g:
            return a_base, h_cfg.new_zeros((B, 1, H, W))  # theta is fixed; th_base is unused
        return a_base, self.cfg_theta_head(h_cfg)

    def field(self, h: torch.Tensor, a_base: torch.Tensor, th_base: torch.Tensor):
        """A's channel now: logits a, conductance g (B, 1, 4, H, W), threshold theta (B, 1, H, W)."""
        B, _, H, W = h.shape
        a = a_base + self.g_head(h).view(B, 1, self.n_g, H, W)
        if self.scalar_g:
            a = a.expand(-1, -1, 4, -1, -1)  # the cell's one gain applies to all four inputs
            return a, self.g_max * torch.sigmoid(a), th_base.new_full((B, 1, H, W), self.theta_fixed)
        th = th_base + self.theta_head(h) if self.run_theta else th_base
        theta = self.theta_min + (self.theta_max - self.theta_min) * torch.sigmoid(th)
        return a, self.g_max * torch.sigmoid(a), theta

    def encode_beacons(self, port_positions, input_positions, grid_size, device):
        """(B, 4, H, W) one-tick warmup beacons at P, A, B and S, each on its own channel."""
        p_pos, s_pos = split_ports(port_positions.to(device=device, dtype=torch.long), grid_size)
        inp = input_positions.to(device=device, dtype=torch.long)
        pos = torch.stack([p_pos, inp[:, 0], inp[:, 1], s_pos], dim=1)  # (B, 4, 2)
        ones = torch.ones((pos.shape[0], len(BEACON_ROLES)), device=device, dtype=torch.float32)
        return InputEncoder(self.pulse_radius).encode_batch(ones, pos, grid_size).to(device)

    def encode_inputs(self, bits, positions, grid_size, device, port_positions=None):
        """(B, 2, H, W) run pulses for A and B. Port geometry comes from warmup a_base; port_positions
        is accepted for call-site compatibility and ignored."""
        del port_positions
        pos = positions.to(device=device, dtype=torch.long)
        return InputEncoder(self.pulse_radius).encode_batch(bits.to(device), pos, grid_size).to(device)

    def _beacon_step(self, h_cfg, u_b, r_b, pulse_b):
        """One configuration tick: held beacons on the default medium, config_ca updates h_cfg."""
        B, C, H, W = u_b.shape
        g_iso = u_b.new_full((B, C, 4, H, W), self.default_g)
        th_iso = u_b.new_full((B, C, H, W), self.default_theta)
        u_b_next, r_b_next = self.media.step_input(u_b, r_b, g_iso, th_iso, pulse=pulse_b)
        return self.config_ca(h_cfg, u_b_next, stochastic_mask=False), u_b_next, r_b_next

    def _configure(self, port_positions, input_positions, grid_size, device, steps, do_ckpt=False):
        """Run the beacon warmup; returns A's baseline wires (a_base, theta_base logit).

        Beacons are held every tick (resistive sources), so the config CA sees a steady
        potential around each terminal while h spreads across the lattice.
        """
        beacons = self.encode_beacons(port_positions, input_positions, grid_size, device)
        B, _, H, W = beacons.shape
        h_cfg = torch.zeros((B, self.hidden_dim, H, W), device=device)
        u_b = torch.zeros_like(beacons)
        r_b = torch.zeros_like(beacons)
        for _ in range(steps):
            if do_ckpt:
                h_cfg, u_b, r_b = checkpoint(self._beacon_step, h_cfg, u_b, r_b, beacons, use_reentrant=False)
            else:
                h_cfg, u_b, r_b = self._beacon_step(h_cfg, u_b, r_b, beacons)
        return self.baseline(h_cfg)

    def _tick(self, h, u, r, pulse, a_base, th_base):
        """One run tick: A's channel on the learned field; B on bright default_g (flood cue), or with
        b_shared on A's learned field in its own channel; then the run CA updates h from A and B."""
        _, g_a, theta_a = self.field(h, a_base, th_base)
        B, _, _, H, W = g_a.shape
        n_other = len(CHANNELS) - 1
        if self.b_shared:
            g = torch.cat([g_a, g_a.expand(-1, n_other, -1, -1, -1)], dim=1)
            th = torch.cat([theta_a, theta_a.expand(-1, n_other, -1, -1)], dim=1)
        else:
            g = torch.cat([g_a, g_a.new_full((B, n_other, 4, H, W), self.default_g)], dim=1)
            th = torch.cat([theta_a, theta_a.new_full((B, n_other, H, W), self.default_theta)], dim=1)
        u_next, r_next, drive = self.media.step_input_with_drive(u, r, g, th, pulse=pulse)
        return self.ca(h, u_next, stochastic_mask=False), u_next, r_next, drive[:, :1]

    def _state_fields(self, h, a_base, th_base):
        a, g, theta = self.field(h, a_base, th_base)
        B, _, H, W = h.shape
        mod = self.g_head(h).view(B, 1, self.n_g, H, W).mean(dim=2)  # run CA's mean logit shift from the baseline
        return {"h": h, "a_base": a_base, "th_base": th_base, "g": g, "theta": theta,
                "g_dir": self.g_max * torch.sigmoid(a_base.expand(-1, -1, 4, -1, -1)), "mod": mod}

    @torch.no_grad()
    def init_state(
        self,
        batch_size: int,
        grid_size: int | Tuple[int, int],
        device: Optional[torch.device] = None,
        port_positions: Optional[torch.Tensor] = None,
        dtype: torch.dtype = torch.float32,
        input_positions: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """State after configuration, before run tick 0: baseline wires set, channels empty, h = 0.
        Defaults to the fixed layout for this grid size."""
        if isinstance(grid_size, int):
            H = W = int(grid_size)
        else:
            H, W = int(grid_size[0]), int(grid_size[1])
        if device is None:
            device = next(self.parameters()).device
        B = int(batch_size)
        a_pos, b_pos, p_pos = fixed_sites((H, W))
        if port_positions is None:
            port_positions = torch.tensor([[p_pos, fixed_sink((H, W))]] * B, dtype=torch.long)
        if input_positions is None:
            input_positions = torch.tensor([[a_pos, b_pos]] * B, dtype=torch.long)
        port_positions = port_positions.to(device=device, dtype=torch.long)
        a_base, th_base = self._configure(port_positions, input_positions, (H, W), device, self.warmup_steps)
        zero_u = torch.zeros((B, len(CHANNELS), H, W), device=device, dtype=dtype)
        h = torch.zeros((B, self.hidden_dim, H, W), device=device, dtype=dtype)
        return {"u": zero_u.clone(), "r": zero_u.clone(), **self._state_fields(h, a_base, th_base)}

    def step_state(
        self,
        state: Dict[str, torch.Tensor],
        pulse: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Advance one run tick (pulse from encode_inputs on the first tick)."""
        u = state["u"]
        if pulse is None:
            pulse = torch.zeros_like(u)
        h, u_next, r_next, _ = self._tick(state["h"], u, state["r"], pulse, state["a_base"], state["th_base"])
        return {"u": u_next, "r": r_next, **self._state_fields(h, state["a_base"], state["th_base"])}

    def readout_deadlines(self, positions: torch.Tensor, port_positions: torch.Tensor, grid_size, T: int) -> torch.Tensor:
        """(B, 2) first scored run tick for (P, S)."""
        if isinstance(grid_size, int):
            H = W = int(grid_size)
        else:
            H, W = int(grid_size[0]), int(grid_size[1])
        B = positions.shape[0]
        last = max(0, T - max(1, self.readout_min_window))
        if self.readout_speed <= 0:
            t0 = min(T - 1, max(0, int(round(self.readout_start_frac * T))))
            return torch.full((B, 2), t0, dtype=torch.long)
        p_port, s_port = split_ports(port_positions.cpu(), (H, W))
        out = []
        for i, (a, b) in enumerate(positions.cpu().tolist()):
            ab = torus_manhattan(tuple(a), tuple(b), H, W)
            row = []
            for port in (p_port[i].tolist(), s_port[i].tolist()):
                path = ab + torus_manhattan(tuple(b), tuple(port), H, W)
                row.append(min(last, int(math.ceil(path / self.readout_speed)) + self.readout_margin))
            out.append(row)
        return torch.tensor(out, dtype=torch.long)

    def _window_readout(self, u_trace: torch.Tensor, ports, deadlines: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Soft/hard max and min of each port's 3x3 peak over ticks >= its deadline."""
        dec = self.decoder
        T = u_trace.shape[1]
        ticks = torch.arange(T, device=u_trace.device)
        smax, smin, hmax, hmin = [], [], [], []
        for k, port in enumerate(ports):
            win = crop_port(u_trace, port).flatten(2)                      # (B, T, 9)
            x = (torch.softmax(dec.spatial_beta * win, dim=-1) * win).sum(-1)  # (B, T) soft spatial max
            xh = win.amax(dim=-1)
            m = ticks.unsqueeze(0) >= deadlines[:, k].to(u_trace.device).unsqueeze(1)
            neg = torch.finfo(x.dtype).min
            w_max = torch.softmax(torch.where(m, dec.temporal_beta * x, torch.full_like(x, neg)), dim=1)
            w_min = torch.softmax(torch.where(m, -dec.temporal_beta * x, torch.full_like(x, neg)), dim=1)
            smax.append((w_max * x).sum(1)); smin.append((w_min * x).sum(1))
            hmax.append(torch.where(m, xh, torch.full_like(xh, -1.0)).amax(1))
            hmin.append(torch.where(m, xh, torch.full_like(xh, 2.0)).amin(1))
        thr, scale = dec.event_threshold, dec.logit_scale
        smax, smin = torch.stack(smax, 1), torch.stack(smin, 1)
        hmax, hmin = torch.stack(hmax, 1), torch.stack(hmin, 1)
        return {
            "logits": scale * (smax - thr), "logits_min": scale * (smin - thr),
            "smooth_peak": smax, "smooth_min": smin, "hard_peak": hmax, "hard_min": hmin,
            "active": (hmin >= thr).to(torch.float32), "on_any": (hmax >= thr).to(torch.float32),
        }

    def forward(
        self,
        bits: torch.Tensor,
        positions: torch.Tensor,
        *,
        port_positions: Optional[torch.Tensor] = None,
        grid_size: int | Tuple[int, int] = 64,
        warmup_steps: Optional[int] = None,
        route_steps: Optional[int] = None,
        record_fields: bool = False,
    ) -> Dict[str, object]:
        device = next(self.parameters()).device
        bits = bits.to(device=device, dtype=torch.float32)
        positions = positions.to(device=device, dtype=torch.long)
        B = bits.shape[0]
        if isinstance(grid_size, int):
            H = W = int(grid_size)
        else:
            H, W = int(grid_size[0]), int(grid_size[1])
        if port_positions is None:
            _, _, p_pos = fixed_sites((H, W))
            port_positions = torch.tensor([[p_pos, fixed_sink((H, W))]], dtype=torch.long).repeat(B, 1, 1)
        port_positions = port_positions.to(device=device, dtype=torch.long)
        p_port, s_port = split_ports(port_positions, (H, W))

        Tw = self.warmup_steps if warmup_steps is None else int(warmup_steps)
        T = self.route_steps if route_steps is None else int(route_steps)
        do_ckpt = self.use_checkpoint and torch.is_grad_enabled() and not record_fields

        # Phase 1: configuration (baseline wires) from the P, A and B beacons.
        a_base, th_base = self._configure(port_positions, positions, (H, W), device, Tw, do_ckpt=do_ckpt)

        # Phase 2: run. A/B are held resistive sources every tick (ports already in a_base).
        pulse = self.encode_inputs(bits, positions, (H, W), device)
        h = torch.zeros((B, self.hidden_dim, H, W), device=device)
        u = torch.zeros((B, len(CHANNELS), H, W), device=device)
        r = torch.zeros_like(u)
        u_steps: List[torch.Tensor] = []
        drive_peak: Optional[torch.Tensor] = None
        mod_min: Optional[torch.Tensor] = None
        mod_max: Optional[torch.Tensor] = None
        g_cost: Optional[torch.Tensor] = None
        energy: Optional[torch.Tensor] = None
        port_power: Optional[torch.Tensor] = None
        a_power: Optional[torch.Tensor] = None
        run_mod: Optional[torch.Tensor] = None
        t_read = min(T - 1, max(0, int(round(self.readout_start_frac * T))))
        deadlines = self.readout_deadlines(positions, port_positions, (H, W), T).to(device)  # (B, 2)
        settle_from = deadlines.min(dim=1).values  # (B,)
        settle: Optional[torch.Tensor] = None
        for t in range(T):
            u_prev = u
            if self.track_run_mod:
                rm = self.g_head(h).abs().mean(dim=(1, 2, 3))
                run_mod = rm if run_mod is None else run_mod + rm
            if self.g_cost_gamma is not None or self.track_energy:
                _, g_a, theta_a = self.field(h, a_base, th_base)
            if self.g_cost_gamma is not None:
                c = (g_a / self.g_max).pow(self.g_cost_gamma).mean(dim=(1, 2, 3, 4))
                g_cost = c if g_cost is None else g_cost + c
            if self.track_energy:
                theta_b = theta_a if self.b_shared else torch.full_like(theta_a, self.default_theta)
                leak = 1.0 + torch.cat([theta_a, theta_b.expand(-1, len(CHANNELS) - 1, -1, -1)], dim=1)
            if do_ckpt:
                h, u, r, drive = checkpoint(self._tick, h, u, r, pulse, a_base, th_base, use_reentrant=False)
            else:
                h, u, r, drive = self._tick(h, u, r, pulse, a_base, th_base)
            if self.track_energy:
                e = (leak * u).mean(dim=(1, 2, 3))
                energy = e if energy is None else energy + e
                pw_a = (leak[:, :1] * u[:, :1]).unsqueeze(1)  # (B, 1, 1, H, W) A's dissipated power
                pp = torch.stack(
                    [crop_port(pw_a, p_port).sum(dim=(1, 2, 3, 4)), crop_port(pw_a, s_port).sum(dim=(1, 2, 3, 4))],
                    dim=1,
                )
                pa = pw_a.sum(dim=(1, 2, 3, 4))
                pp = pp * (t >= deadlines).to(pp.dtype)
                port_power = pp if port_power is None else port_power + pp
                a_power = pa if a_power is None else a_power + pa
            if self.track_settle:
                du = (u - u_prev).abs().mean(dim=(1, 2, 3)) * (t >= settle_from).to(u.dtype)
                settle = du if settle is None else settle + du
            u_steps.append(u[:, :1])  # P and S read A's channel only
            drive_peak = drive if drive_peak is None else torch.maximum(drive_peak, drive)
            with torch.no_grad():
                mod_t = self.g_head(h).mean(dim=1, keepdim=True)
                mod_min = mod_t if mod_min is None else torch.minimum(mod_min, mod_t)
                mod_max = mod_t if mod_max is None else torch.maximum(mod_max, mod_t)

        fields = self._state_fields(h, a_base, th_base)
        u_trace = torch.stack(u_steps, dim=1)  # (B, T, 1, H, W): A's channel
        dec_p = self.decoder.decode(crop_port(u_trace, p_port), eval_start=t_read)
        dec_s = self.decoder.decode(crop_port(u_trace, s_port), eval_start=t_read)
        # Each readout is (B, 1); stack them as (B, 2) = (P, S).
        decoded = {k: torch.cat([dec_p[k], dec_s[k]], dim=1) for k in ("logits", "smooth_peak", "hard_peak", "active", "latency")}
        if self.readout_speed > 0:
            decoded.update(self._window_readout(u_trace, (p_port, s_port), deadlines))
        coverage = u_trace.amax(dim=1).mean(dim=(-3, -2, -1))

        result: Dict[str, object] = {
            **decoded,
            "u_trace": u_trace,
            "coverage": coverage,
            "drive_peak": drive_peak,  # (B, 1, H, W) max neighbour drive on A's channel per cell over the run
            "mod_min": mod_min,  # (B, 1, H, W) run CA's lowest mean logit shift from the baseline
            "mod_max": mod_max,
            "port_positions": port_positions,
            "g": fields["g"],
            "g_cost": None if g_cost is None else g_cost / max(1, T),  # (B,) mean over run ticks
            "energy": None if energy is None else energy / max(1, T),  # (B,) mean dissipated power per cell
            # (B, 2) = (P, S): A's power dissipated in each 3x3 port window, summed over the window, mean per
            # tick over the readout window
            "port_power": None if port_power is None else port_power / (T - deadlines).clamp_min(1).to(port_power.dtype),
            "deadlines": deadlines,
            # (B,) mean |u(t+1) - u(t)| per cell per tick from the first deadline on: 0 = settled
            "settle": None if settle is None else settle / (T - settle_from).clamp_min(1).to(settle.dtype),
            "run_mod": None if run_mod is None else run_mod / max(1, T),  # (B,) mean |run CA logit shift|
            "a_power": None if a_power is None else a_power / max(1, T),  # (B,) A's power over the whole grid
            "g_dir": fields["g_dir"],
            "theta": fields["theta"],
            "final_state": {"u": u, "r": r, **fields},
        }
        if record_fields:
            result["history"] = {
                "h": h.detach().unsqueeze(1),
                "g": fields["g"].detach().unsqueeze(1),
                "theta": fields["theta"].detach().unsqueeze(1),
            }
        return result


def fixed_sites(
    grid_size: int | Tuple[int, int],
) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    """Transistor layout: a straight signal wire A -> P, with the gate B just beside it.

    P is at the centre. A (signal) sits on P's row 7W/16 to the left, so the shortest route
    A -> P is a straight horizontal wire (28 cells on 64x64; the way round the torus is 36).
    B (gate) sits 3 rows off that wire, next to the point X that is 3/7 of the way from A to P.

    Why this is easy to gate: B's influence (through the modulator state, which spreads one
    cell per tick including diagonals) reaches X in ~3 ticks, while A's wave needs 12 ticks to
    get there, so the gate can close X before the signal passes. The 3-row offset keeps B's
    3x3 pulse off the wire itself, so B's own wave only reaches P if the field lets it.

    Returns ((y_a, x_a), (y_b, x_b), (y_p, x_p)).
    On a 64x64 grid this is A=(32, 4), B=(29, 16), P=(32, 32).
    """
    if isinstance(grid_size, int):
        H = W = int(grid_size)
    else:
        H, W = int(grid_size[0]), int(grid_size[1])
    y_p, x_p = H // 2, W // 2
    x_a = x_p - (7 * W) // 16
    x_gate = x_a + (3 * W) // 16
    y_b = y_p - max(3, (3 * H) // 64)
    return (y_p, x_a), (y_b, x_gate), (y_p, x_p)


def fixed_sink(grid_size: int | Tuple[int, int]) -> Tuple[int, int]:
    """Fixed sink S: on the far side of A's path from B, as far from A as P is.
    On a 64x64 grid S = (48, 16) (A = (32, 4), B = (29, 16), P = (32, 32))."""
    if isinstance(grid_size, int):
        H = W = int(grid_size)
    else:
        H, W = int(grid_size[0]), int(grid_size[1])
    (y_a, x_a), _, (y_p, _) = fixed_sites((H, W))
    return (y_p + H // 4) % H, (x_a + (3 * W) // 16) % W


def split_ports(port_positions: torch.Tensor, grid_size) -> Tuple[torch.Tensor, torch.Tensor]:
    """Ports as (P (B, 2), S (B, 2)). port_positions is (B, 2, 2) = [P, S], or (B, 2) = P only,
    in which case S is the fixed sink for this grid."""
    if port_positions.dim() == 3:
        return port_positions[:, 0, :], port_positions[:, 1, :]
    sink = torch.tensor([fixed_sink(grid_size)], dtype=torch.long, device=port_positions.device)
    return port_positions, sink.repeat(port_positions.shape[0], 1)


def torus_manhattan(u: Tuple[int, int], v: Tuple[int, int], H: int, W: int) -> int:
    """Grid (4-neighbour) distance on the torus: the fewest ticks a wave needs from u to v."""
    dy = abs(u[0] - v[0]) % H
    dx = abs(u[1] - v[1]) % W
    return min(dy, H - dy) + min(dx, W - dx)


def layout_solvable(
    a: Tuple[int, int],
    b: Tuple[int, int],
    p: Tuple[int, int],
    grid_size: int | Tuple[int, int],
    route_steps: int,
    *,
    sink: Optional[Tuple[int, int]] = None,
    min_sep: int = 4,
    sink_sep: int = 8,
    slack: int = 10,
) -> bool:
    """Whether a transistor can be built for this layout within the run window.

    - Ports must not overlap: every pair at least min_sep cells apart (Chebyshev).
    - Causality: the slowest design that always works routes A's wire past B and on to P,
      so B's influence can cut it right where it starts. That needs the A -> B -> P trip
      (grid distance, 1 cell per tick) to fit in the run window with `slack` ticks to spare
      for the gate to act and for P to read the arrival.
    Layouts failing either test can never be solved by any field, so they are dropped.
    """
    if isinstance(grid_size, int):
        H = W = int(grid_size)
    else:
        H, W = int(grid_size[0]), int(grid_size[1])

    def cheb(u, v) -> int:
        dy = abs(u[0] - v[0]) % H
        dx = abs(u[1] - v[1]) % W
        return max(min(dy, H - dy), min(dx, W - dx))

    if min(cheb(a, b), cheb(a, p), cheb(b, p)) < min_sep:
        return False
    budget = int(route_steps) - int(slack)
    if torus_manhattan(a, b, H, W) + torus_manhattan(b, p, H, W) > budget:
        return False
    if sink is None:
        return True
    # The sink must be distinguishable from P, clear of A and B, and reachable via B in time
    # (B diverts A's signal to S, so the A -> B -> S trip must fit the window too).
    if cheb(sink, p) < sink_sep or min(cheb(sink, a), cheb(sink, b)) < min_sep:
        return False
    return torus_manhattan(a, b, H, W) + torus_manhattan(b, sink, H, W) <= budget


def sample_layouts(
    n: int,
    grid_size: int | Tuple[int, int] = 64,
    *,
    generator: Optional[torch.Generator] = None,
    route_steps: int = 96,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fully random switch layouts: A, B, P and S uniform over the grid, keeping only those that
    pass layout_solvable (no overlapping ports; S distinguishable from P; A -> B -> P and
    A -> B -> S both fit the run window).

    Returns positions (n, 2, 2) = (A, B) and port_positions (n, 2, 2) = (P, S).
    """
    if isinstance(grid_size, int):
        H = W = int(grid_size)
    else:
        H, W = int(grid_size[0]), int(grid_size[1])
    gen = generator
    pos_out, port_out = [], []
    tries, max_tries = 0, 2000 * max(1, int(n))
    while len(pos_out) < n:
        tries += 1
        if tries > max_tries:
            raise ValueError(
                f"no solvable layouts on a {H}x{W} grid with route_steps={route_steps}: "
                "the run window is too short for A -> B -> P"
            )
        ys = torch.randint(0, H, (4,), generator=gen).tolist()
        xs = torch.randint(0, W, (4,), generator=gen).tolist()
        A, Bp, P, S = (ys[0], xs[0]), (ys[1], xs[1]), (ys[2], xs[2]), (ys[3], xs[3])
        if not layout_solvable(A, Bp, P, (H, W), route_steps, sink=S):
            continue
        pos_out.append([A, Bp])
        port_out.append([P, S])
    return torch.tensor(pos_out, dtype=torch.long), torch.tensor(port_out, dtype=torch.long)


def sample_jittered_layouts(
    n: int,
    grid_size: int | Tuple[int, int] = 64,
    jitter: int = 4,
    *,
    generator: Optional[torch.Generator] = None,
    route_steps: int = 96,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Layouts near the fixed transistor: each of A, B, P, S is shifted by at most `jitter`
    cells (independent integer offsets on the torus). Only solvable layouts are kept.

    Curriculum bridge between fixed_sites and fully random sample_layouts.
    Returns positions (n, 2, 2) = (A, B) and port_positions (n, 2, 2) = (P, S).
    """
    if isinstance(grid_size, int):
        H = W = int(grid_size)
    else:
        H, W = int(grid_size[0]), int(grid_size[1])
    a0, b0, p0 = fixed_sites((H, W))
    s0 = fixed_sink((H, W))
    j = max(0, int(jitter))
    gen = generator

    def _shift(y: int, x: int) -> Tuple[int, int]:
        if j == 0:
            return y, x
        dy = int(torch.randint(-j, j + 1, (1,), generator=gen).item())
        dx = int(torch.randint(-j, j + 1, (1,), generator=gen).item())
        return (y + dy) % H, (x + dx) % W

    pos_out, port_out = [], []
    tries, max_tries = 0, 2000 * max(1, int(n))
    while len(pos_out) < n:
        tries += 1
        if tries > max_tries:
            raise ValueError(
                f"no solvable jittered layouts on {H}x{W} with jitter={j}, route_steps={route_steps}"
            )
        A, Bp, P, S = _shift(*a0), _shift(*b0), _shift(*p0), _shift(*s0)
        if not layout_solvable(A, Bp, P, (H, W), route_steps, sink=S):
            continue
        pos_out.append([A, Bp])
        port_out.append([P, S])
    return torch.tensor(pos_out, dtype=torch.long), torch.tensor(port_out, dtype=torch.long)


def curriculum_layout_at(
    step: int,
    total_steps: int,
    *,
    fixed_frac: float = 0.50,
    jitter_frac: float = 0.0,
    jitter_max: int = 12,
) -> Tuple[str, int, str]:
    """Training layout for this optimizer step: fixed → random (jitter stage unused).

    Returns (layout, jitter_radius, label). `jitter_frac` / `jitter_max` are accepted for
    call-site compatibility but ignored — curriculum is two-phase only.
    Progress is measured by (step - 1) / total_steps so step 1 starts at the beginning.
    """
    del jitter_frac, jitter_max
    total = max(1, int(total_steps))
    t = max(0.0, min(1.0, (max(1, int(step)) - 1) / float(total)))
    fixed_frac = max(0.0, float(fixed_frac))
    if t < fixed_frac:
        return "fixed", 0, "fixed"
    return "random", 0, "random"


class FixedLayoutGate:
    """Ends the curriculum's fixed phase early once the fixed layout is solved `patience` steps in a row."""

    def __init__(self, patience: int):
        self.patience = int(patience)
        self.run = 0
        self.done = False

    def update(self, solved: bool) -> bool:
        if self.patience <= 0 or self.done:
            return self.done
        self.run = self.run + 1 if solved else 0
        self.done = self.run >= self.patience
        return self.done


# Input bit pairs (A, B). "all" = full truth table; "active" = A fires (pass 10 + divert 11).
CASE_SETS: Dict[str, Tuple[Tuple[float, float], ...]] = {
    "all": ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)),
    "active": ((1.0, 0.0), (1.0, 1.0)),
}


def sample_routing_batch(
    batch_size: int,
    grid_size: int | Tuple[int, int] = 64,
    *,
    seed: Optional[int] = None,
    device: Optional[torch.device] = None,
    layout: str = "random",
    route_steps: int = 96,
    jitter: int = 4,
    cases: str = "all",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample switch episodes; targets (B, 2) = (P: A and not B, S: A and B).

    port_positions is (B, 2, 2) = (P, S).

    cases="all": balanced (00, 10, 01, 11). cases="active": only (10, 11) — A fires, so every
    episode needs pass-vs-divert. Training and held-out both use "active".

    layout="random" (default): batch_size // n_cases random layouts, each run on every case in
    the set (batch_size must be a multiple of n_cases).
    layout="jitter": same around fixed_sites.
    layout="fixed": every episode uses fixed_sites, cases in set order.
    """
    if cases not in CASE_SETS:
        raise ValueError(f"cases must be one of {sorted(CASE_SETS)}, got {cases!r}")
    case_bits = torch.tensor(CASE_SETS[cases], dtype=torch.float32)
    n_cases = int(case_bits.shape[0])

    gen = torch.Generator()
    if seed is not None:
        gen.manual_seed(int(seed))
    else:
        gen.seed()

    if layout == "random":
        if int(batch_size) % n_cases:
            raise ValueError(f"random layouts need batch_size divisible by {n_cases}")
        n_layouts = int(batch_size) // n_cases
        lay_pos, lay_port = sample_layouts(n_layouts, grid_size, generator=gen, route_steps=route_steps)
        bits = case_bits.repeat(n_layouts, 1)
        positions = lay_pos.repeat_interleave(n_cases, dim=0)
        port_positions = lay_port.repeat_interleave(n_cases, dim=0)
    elif layout == "jitter":
        if int(batch_size) % n_cases:
            raise ValueError(f"jitter layouts need batch_size divisible by {n_cases}")
        n_layouts = int(batch_size) // n_cases
        lay_pos, lay_port = sample_jittered_layouts(
            n_layouts, grid_size, jitter=jitter, generator=gen, route_steps=route_steps
        )
        bits = case_bits.repeat(n_layouts, 1)
        positions = lay_pos.repeat_interleave(n_cases, dim=0)
        port_positions = lay_port.repeat_interleave(n_cases, dim=0)
    elif layout == "fixed":
        reps = (int(batch_size) + n_cases - 1) // n_cases
        bits = case_bits.repeat(reps, 1)[:batch_size]
        a_pos, b_pos, p_pos = fixed_sites(grid_size)
        positions = torch.tensor([a_pos, b_pos], dtype=torch.long).view(1, 2, 2).repeat(int(batch_size), 1, 1)
        port_positions = torch.tensor([[p_pos, fixed_sink(grid_size)]], dtype=torch.long).repeat(int(batch_size), 1, 1)
    else:
        raise ValueError(f"layout must be 'fixed', 'jitter', or 'random', got {layout!r}")
    targets = torch.stack([LOGIC_TARGETS[TASK](bits[:, 0], bits[:, 1]), SINK_TARGET(bits[:, 0], bits[:, 1])], dim=1)

    if device is not None:
        bits = bits.to(device)
        targets = targets.to(device)
        positions = positions.to(device)
        port_positions = port_positions.to(device)
    return bits, targets, positions, port_positions


def balanced_accuracy(active: torch.Tensor, targets: torch.Tensor) -> float:
    """Mean of the accuracy on cases that should fire and on cases that should stay silent.

    For the transistor only 1 of 4 cases fires, so plain accuracy rewards "always silent" with
    0.75; balanced accuracy scores that 0.5, the same as doing nothing.
    """
    a = active.view(-1) > 0.5
    t = targets.view(-1).to(active.device) > 0.5
    parts = [float((a[m] == t[m]).float().mean()) for m in (t, ~t) if bool(m.any())]
    return sum(parts) / len(parts) if parts else 0.0


def output_ok(out: Dict[str, object], targets: torch.Tensor) -> torch.Tensor:
    """(B, 2) 1.0 where an output is right. With a deadline readout, a port that should fire must be on for its
    whole window and one that should stay silent must never cross the threshold in it."""
    tgt = targets.to(out["active"].device) > 0.5
    if "on_any" in out:
        return torch.where(tgt, out["active"], 1.0 - out["on_any"])
    return (out["active"] == tgt.to(out["active"].dtype)).to(torch.float32)


def balanced_ok(ok: torch.Tensor, targets: torch.Tensor) -> float:
    """Mean of output_ok on outputs that should fire and on outputs that should stay silent."""
    t = targets.view(-1).to(ok.device) > 0.5
    o = ok.view(-1)
    parts = [float(o[m].mean()) for m in (t, ~t) if bool(m.any())]
    return sum(parts) / len(parts) if parts else 0.0


def select_logits(out: Dict[str, object], targets: torch.Tensor) -> torch.Tensor:
    """Logits scored against targets: soft min over the window where a port should fire, soft max elsewhere."""
    if "logits_min" not in out:
        return out["logits"]
    tgt = targets.to(out["logits"].device) > 0.5
    return torch.where(tgt, out["logits_min"], out["logits"])


def routing_loss(
    out: Dict[str, object],
    targets: torch.Tensor,
    *,
    fn_weight: float = 2.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Class-balanced BCE on P and S, with heavier weight on missed fires.

    Positive targets (port should fire) are weighted by fn_weight relative to
    negative targets (port should stay off). Same rule for P and S. fn_weight=1
    is plain class-balanced BCE; default 2 makes "should fire but didn't" cost
    more than "correctly stayed off", so quiet-on-both stops looking like a win.

    Returns (loss, plain unweighted BCE for logging).
    """
    logits = select_logits(out, targets)
    tgt = targets.to(logits.device, logits.dtype)
    per = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
    pos = tgt > 0.5
    w_pos = max(0.0, float(fn_weight))
    parts: List[torch.Tensor] = []
    weights: List[float] = []
    if bool(pos.any()):
        parts.append(per[pos].mean())
        weights.append(w_pos)
    if bool((~pos).any()):
        parts.append(per[~pos].mean())
        weights.append(1.0)
    if not parts:
        loss = per.mean()
    else:
        w = torch.tensor(weights, device=per.device, dtype=per.dtype)
        stacked = torch.stack(parts)
        loss = (w * stacked).sum() / w.sum().clamp_min(1e-8)
    return loss, per.mean()


def port_contrast_loss(
    out: Dict[str, object],
    targets: torch.Tensor,
    *,
    eps: float = 1e-3,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """-log(share of port power that lands at the port that should fire), plus routing efficiency.

    P_right / (P_right + P_wrong) uses A's power dissipated in each port window (out["port_power"]).
    eps keeps the ratio defined when both ports are dark (it then sits near 1/2 and the BCE term
    has to light a port). Episodes with no port to fire (case 00) are skipped.
    Efficiency is P_right / A's power over the whole grid, for logging.
    Returns (loss, mean efficiency), or (None, None) without power tracking.
    """
    pp = out.get("port_power")
    if pp is None:
        return None, None
    tgt = targets.to(pp.device, pp.dtype)
    has = tgt.sum(dim=1) > 0
    if not bool(has.any()):
        return None, None
    right = (pp * tgt).sum(dim=1)[has]
    total_ports = pp.sum(dim=1)[has]
    loss = -torch.log((right + eps) / (total_ports + 2 * eps)).mean()
    eff = (right / out["a_power"][has].clamp_min(1e-8)).mean()
    return loss, eff


@torch.no_grad()
def evaluate_routing(
    model: WaveguideRouter,
    *,
    n: int = HELDOUT_N,
    grid_size: int | Tuple[int, int] = 64,
    seed: int = HELDOUT_SEED,
    batch_size: int = 16,
    layout: str = "random",
    jitter: int = 4,
    cases: str = "active",
) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    train_sharpness = float(model.media.sharpness)
    model.set_sharpness(None)  # always judge the real (sharp) medium
    device = next(model.parameters()).device
    n_cases = len(CASE_SETS[cases])

    bits_all, targets_all, pos_all, port_all = sample_routing_batch(
        n, grid_size, seed=seed, device=device, layout=layout,
        route_steps=model.route_steps, jitter=jitter, cases=cases,
    )
    ok_list = []
    out_ok_list = []
    bce_sum = 0.0
    cov_pos_list = []
    latencies = []
    peak_on: List[torch.Tensor] = []
    peak_off: List[torch.Tensor] = []
    n_total = bits_all.shape[0]

    for start in range(0, n_total, max(1, int(batch_size))):
        end = min(n_total, start + max(1, int(batch_size)))
        b = bits_all[start:end]
        tgt = targets_all[start:end]
        pos = pos_all[start:end]
        port = port_all[start:end]
        out = model(b, pos, port_positions=port, grid_size=grid_size)
        logits = select_logits(out, tgt)
        bce = F.binary_cross_entropy_with_logits(logits, tgt.to(logits.dtype))
        bce_sum += float(bce.item()) * (end - start)
        out_ok = output_ok(out, tgt)                # (b, 2) = (P, S), 1 = right
        out_ok_list.append(out_ok)
        ok_list.append(out_ok.min(dim=1).values)    # episode right = both outputs right
        fire = tgt > 0.5
        peak = torch.where(fire.to(out["smooth_peak"].device), out.get("smooth_min", out["smooth_peak"]), out["smooth_peak"])
        peak_on.append(peak[fire])
        peak_off.append(peak[~fire])
        ep_fire = fire.any(dim=1)
        if ep_fire.any():
            cov_pos_list.append(out["coverage"][ep_fire])
        lat = out["latency"]
        lat_mask = fire & (lat >= 0)
        if lat_mask.any():
            latencies.append(lat[lat_mask].to(torch.float32))

    ok = torch.cat(ok_list, dim=0)
    a_on = bits_all[:, 0] > 0.5
    b_on = bits_all[:, 1] > 0.5

    def _q(mask: torch.Tensor) -> float:
        return float(ok[mask].mean().item()) if mask.any() else 0.0

    cov_pos = float(torch.cat(cov_pos_list).mean().item()) if cov_pos_list else 0.0
    mean_lat = float(torch.cat(latencies).mean().item()) if latencies else 0.0
    on = torch.cat(peak_on)
    off = torch.cat(peak_off)
    model.train(was_training)
    model.set_sharpness(train_sharpness)
    out_ok = torch.cat(out_ok_list, dim=0)          # (n, 2)
    tgt_all = targets_all > 0.5
    fire_acc = float(out_ok[tgt_all].mean().item()) if tgt_all.any() else 0.0
    silent_acc = float(out_ok[~tgt_all].mean().item()) if (~tgt_all).any() else 0.0
    return {
        "acc": float(ok.mean().item()),             # episodes with both P and S right
        "bal_acc": 0.5 * (fire_acc + silent_acc),   # over all (P, S) outputs
        "p_acc": float(out_ok[:, 0].mean().item()),
        "s_acc": float(out_ok[:, 1].mean().item()),
        "q00": _q((~a_on) & (~b_on)),
        "q10": _q(a_on & (~b_on)),
        "q01": _q((~a_on) & b_on),
        "q11": _q(a_on & b_on),
        "bce": bce_sum / max(1, n_total),
        "coverage": cov_pos,
        "latency": mean_lat,
        # Fraction of layouts with every case in the set right (episodes grouped per layout).
        "layouts_solved": (
            float(ok.view(-1, n_cases).min(dim=1).values.mean().item())
            if ok.numel() % n_cases == 0 else float(ok.min().item())
        ),
        "peak_on_min": float(on.min().item()) if on.numel() else 1.0,
        "peak_off_max": float(off.max().item()) if off.numel() else 0.0,
    }


def routing_blob_from_model(
    model: WaveguideRouter,
    extra: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    blob: Dict[str, object] = {
        "_waveguide_router": True,
        "version": "6.0",
        "spec": model.spec(),
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
    }
    blob["gene_code"] = gene_code(blob)
    if extra:
        blob.update(extra)
    run = blob.get("run")
    step = blob.get("step")
    blob["checkpoint_id"] = f"{run}-{int(step)}" if (run is not None and step is not None) else blob["gene_code"]
    return blob


def routing_model_from_blob(
    blob: Dict[str, object],
    device: Optional[torch.device] = None,
) -> WaveguideRouter:
    spec = blob["spec"]
    if spec.get("arch") not in (ARCH, ARCH_LEAN, ARCH_SHARED, ARCH_SCALAR):
        raise ValueError(
            f"checkpoint architecture {spec.get('arch', 'pre-v3')!r} is not {ARCH!r}, {ARCH_LEAN!r}, {ARCH_SHARED!r} or {ARCH_SCALAR!r}; "
            "it cannot be loaded into the configuration + run-CA transistor"
        )
    model = WaveguideRouter(
        hidden_dim=spec.get("hidden_dim", 16),
        mlp_dim=spec.get("mlp_dim", 64),
        warmup_steps=spec.get("warmup_steps", 128),
        route_steps=spec.get("route_steps", 96),
        pulse_radius=spec.get("pulse_radius", 1),
        g_max=spec.get("g_max", 0.78),
        theta_min=spec.get("theta_min", 0.35),
        theta_max=spec.get("theta_max", 0.90),
        default_g=spec.get("default_g", 0.65),
        a_init_g=spec.get("a_init_g", 0.40),
        default_theta=spec.get("default_theta", 0.50),
        event_threshold=spec.get("event_threshold", 0.05),
        # Checkpoints saved before the rescale trained with OutputDecoder's original constants.
        decoder_logit_scale=spec.get("decoder_logit_scale", 8.0),
        decoder_temporal_beta=spec.get("decoder_temporal_beta", 12.0),
        decoder_spatial_beta=spec.get("decoder_spatial_beta", 16.0),
        ca_residual_scale=spec.get("ca_residual_scale", 0.1),
        final_sharpness=spec.get("final_sharpness", 12.0),
        decay=spec.get("decay", True),
        run_theta=spec.get("run_theta", True),
        b_shared=spec.get("b_shared", False),
        scalar_g=spec.get("scalar_g", False),
        theta_fixed=spec.get("theta_fixed", 0.35),
        readout_start_frac=spec.get("readout_start_frac", 0.0),
        readout_speed=spec.get("readout_speed", 0.0),
        readout_margin=spec.get("readout_margin", 4),
        readout_min_window=spec.get("readout_min_window", 10),
        hill_n=spec.get("hill_n", 1.0),
    )
    model.load_state_dict(blob["state_dict"], strict=True)
    model.set_sharpness(None)
    if device is not None:
        model.to(device)
    model.eval()
    model._weights_loaded = True
    return model


def lr_at(step: int, lr: float, warmup_steps: int) -> float:
    """Linear learning-rate warmup from lr / warmup_steps to lr over the first warmup_steps steps."""
    if warmup_steps <= 0:
        return float(lr)
    return float(lr) * min(1.0, step / float(warmup_steps))


def train_routing_job(
    *,
    seed_path: Optional[str] = None,
    grid_size: int = 64,
    steps: int = 2000,
    batch_size: int = 16,
    lr: float = 3e-4,
    warmup_steps: int = 128,
    route_steps: int = 96,
    hidden_dim: int = 16,
    mlp_dim: int = 64,
    ca_residual_scale: float = 0.1,
    layout: str = "random",
    curriculum_fixed_frac: float = 0.50,
    curriculum_solved_steps: int = 0,
    curriculum_jitter_frac: float = 0.0,
    curriculum_jitter_max: int = 12,
    default_g: float = 0.65,
    a_init_g: float = 0.40,
    decay: bool = True,
    run_theta: bool = True,
    b_shared: bool = False,
    g_cost: float = 0.0,
    g_cost_gamma: float = 0.5,
    scalar_g: bool = False,
    g_max: float = 0.78,
    energy_cost: float = 0.0,
    energy_ramp_steps: int = 200,
    contrast_cost: float = 0.0,
    readout_start_frac: float = 0.0,
    readout_speed: float = 0.0,
    readout_margin: int = 4,
    run_mod_cost: float = 0.0,
    settle_cost: float = 0.0,
    hill_n: Optional[float] = None,
    bistable_g_max: float = 2.0,
    bistable_default_g: float = 1.2,
    hill_ramp_steps: int = 500,
    hill_gate: float = 0.9,
    hill_slope_floor: float = 0.05,
    fn_weight: float = 2.0,
    jitter: int = 4,
    surrogate_beta: Optional[float] = None,
    surrogate_height: float = 0.3,
    lr_warmup_steps: int = 50,
    eval_every: int = 10,
    save_every: int = 25,
    heldout_n: int = HELDOUT_N,
    status_writer: Optional[Callable[[Dict[str, object]], None]] = None,
    save_dir: str = "data",
    run_id: Optional[str] = None,
    device: Optional[torch.device] = None,
) -> Optional[str]:
    """Train the wave transistor (P fires iff A and not B) with class-balanced BCE.

    The forward pass is always the real sharp medium. With surrogate_beta set, backprop uses
    the surrogate threshold derivative height / (1 + beta |x|)^2 (None = exact gradients).
    Held-out evaluation runs without gradients, i.e. the exact medium.

    Train and held-out both use cases="active" (10 pass + 11 divert only); 00/01 are dropped.
    layout="curriculum": fixed → random; held-out stays on random so the logged score measures
    position invariance. (jitter_* args ignored; kept for call-site compatibility.)
    """
    del curriculum_jitter_frac, curriculum_jitter_max
    status = status_writer or (lambda update: None)
    run_id = run_id or uuid.uuid4().hex[:4]
    seed_int = int(run_id, 16) if all(c in "0123456789abcdef" for c in run_id.lower()) else 0
    torch.manual_seed(seed_int)
    use_curriculum = layout == "curriculum"
    train_cases = "active"
    n_train_cases = len(CASE_SETS[train_cases])

    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

    model = WaveguideRouter(
        hidden_dim=hidden_dim,
        mlp_dim=mlp_dim,
        warmup_steps=warmup_steps,
        route_steps=route_steps,
        ca_residual_scale=ca_residual_scale,
        default_g=float(default_g),
        a_init_g=float(a_init_g),
        decay=bool(decay),
        run_theta=bool(run_theta),
        b_shared=bool(b_shared),
        scalar_g=bool(scalar_g),
        g_max=float(g_max),
        readout_start_frac=float(readout_start_frac),
        readout_speed=float(readout_speed),
        readout_margin=int(readout_margin),
    ).to(device)
    seed_optimizer = None
    warm_started = False
    if seed_path and os.path.isfile(seed_path):
        try:
            blob = torch.load(seed_path, map_location=device, weights_only=False)
            if isinstance(blob, dict) and blob.get("_waveguide_router"):
                loaded = routing_model_from_blob(blob, device=device)
                model.load_state_dict(loaded.state_dict(), strict=True)
                # Keep the seed's medium knobs (not the fresh-constructor defaults).
                model.g_max = float(loaded.g_max)
                model.default_g = float(loaded.default_g)
                model.a_init_g = float(loaded.a_init_g)
                model.hill_n = float(loaded.hill_n)
                model.media.hill_n = model.hill_n
                seed_optimizer = blob.get("optimizer")
                warm_started = True
                print(f"Warm-starting WaveguideRouter from {seed_path}")
        except Exception as e:
            print(f"Skipping warm-start from {seed_path}: {e}")

    # Move the whole medium (exponent, A's g_max, beacon g) from the starting model's values to the
    # bistable target in steps of 1 / hill_ramp_steps, advancing only while the running training
    # balanced accuracy is at least hill_gate. g_max and beacon g interpolate geometrically.
    # set_medium does not rebias cfg heads and does not freeze g_head.
    medium_from = (model.hill_n, model.g_max, model.default_g)
    medium_to = medium_from if hill_n is None else (float(hill_n), float(bistable_g_max), float(bistable_default_g))
    ramp_t = 0.0 if medium_to != medium_from else 1.0
    ramp_bal = None

    def apply_medium(t: float) -> None:
        (n0, g0, d0), (n1, g1, d1) = medium_from, medium_to
        model.set_medium(n0 + (n1 - n0) * t, g0 * (g1 / g0) ** t, d0 * (d1 / d0) ** t)

    model.media.hill_slope_floor = float(hill_slope_floor) if max(medium_from[0], medium_to[0]) > 1.0 else 0.0

    model.train()
    model.g_cost_gamma = float(g_cost_gamma) if g_cost > 0 else None
    model.readout_start_frac = float(readout_start_frac)
    model.readout_speed = float(readout_speed)
    model.readout_margin = int(readout_margin)
    model.track_energy = energy_cost > 0 or contrast_cost > 0
    model.track_run_mod = run_mod_cost > 0
    model.track_settle = settle_cost > 0
    model.media.surrogate_beta = surrogate_beta
    model.media.surrogate_height = float(surrogate_height)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr))
    if seed_optimizer is not None:
        # Resume with the adapted per-parameter step sizes; a fresh Adam's first steps move every
        # parameter by ~lr, which can tip a model that sits near the propagation cliff.
        try:
            optimizer.load_state_dict(seed_optimizer)
            print("Restored optimizer state from the checkpoint")
        except Exception as e:
            print(f"Could not restore optimizer state ({e}); starting Adam fresh")
    for group in optimizer.param_groups:
        group["lr"] = float(lr)

    # Held-out tracks position invariance under curriculum (same active cases as train).
    eval_layout = "random" if use_curriculum else layout
    train_batch_size = int(batch_size)
    if train_batch_size % n_train_cases:
        train_batch_size = max(n_train_cases, train_batch_size - train_batch_size % n_train_cases)
    if layout == "fixed":
        train_batch_size, heldout_n = n_train_cases, n_train_cases
        eval_layout = "fixed"
    elif int(heldout_n) % n_train_cases:
        heldout_n = max(n_train_cases, int(heldout_n) - int(heldout_n) % n_train_cases)

    start = evaluate_routing(
        model, n=heldout_n, grid_size=grid_size, layout=eval_layout,
        jitter=jitter if eval_layout == "jitter" else 4, cases=train_cases,
    )
    stage0 = (
        curriculum_layout_at(1, steps, fixed_frac=curriculum_fixed_frac)[2]
        if use_curriculum else layout
    )
    print(
        f"Wave transistor {run_id}: config + run CA ({model.spec()['arch']}) layout={layout} grid={grid_size}x{grid_size} "
        f"hidden={hidden_dim} warmup={warmup_steps} route={route_steps} steps={steps} batch={train_batch_size} "
        f"lr={lr:g} (warmup {lr_warmup_steps} steps, optimizer {'restored' if seed_optimizer is not None else 'fresh'}) sharpness={model.final_sharpness:g} "
        f"gradients={'surrogate beta=%g height=%g' % (surrogate_beta, surrogate_height) if surrogate_beta is not None else 'exact'} "
        f"loss=class-balanced BCE fn_weight={float(fn_weight):g} train_cases={train_cases}({n_train_cases}) "
        f"device={device}"
        + (" warm-start" if warm_started else "")
        + (
            f" curriculum=fixed:{curriculum_fixed_frac:.0%}->random"
            + (f" (or after {int(curriculum_solved_steps)} solved steps in a row)" if curriculum_solved_steps > 0 else "")
            if use_curriculum else ""
        )
        + f" default_g={model.default_g:g} a_init_g={model.a_init_g:g}"
        + f" decay={model.decay} run_theta={model.run_theta} b_shared={model.b_shared}"
        + (f" g_cost={float(g_cost):g}*mean((g/g_max)^{float(g_cost_gamma):g})" if g_cost > 0 else "")
        + (f" scalar_g theta_fixed={model.theta_fixed:g}" if model.scalar_g else "")
        + f" g_max={model.g_max:g}"
        + (f" energy_cost={float(energy_cost):g}*mean((1+theta)u) (off on the fixed layout, then ramped over"
           f" {int(energy_ramp_steps)} steps)" if energy_cost > 0 else "")
        + (f" contrast_cost={float(contrast_cost):g}*-log(P_right/(P_right+P_wrong)) (port-window power)"
           if contrast_cost > 0 else "")
        + (
            f" readout=deadline ceil(path/{model.readout_speed:g})+{model.readout_margin} (>= {model.readout_min_window}"
            f" ticks scored), on throughout / off throughout"
            if model.readout_speed > 0
            else (f" readout=ticks {int(round(model.readout_start_frac * route_steps))}-{route_steps - 1}"
                  if model.readout_start_frac > 0 else "")
        )
        + (f" run_mod_cost={float(run_mod_cost):g}*mean|run CA logit shift|" if run_mod_cost > 0 else "")
        + (f" settle_cost={float(settle_cost):g}*mean|u(t+1)-u(t)| from the first deadline" if settle_cost > 0 else "")
        + (
            f" hill_ramp will apply -> n={medium_to[0]:g} g_max={medium_to[1]:g} beacon_g={medium_to[2]:g}"
            f" in {int(hill_ramp_steps)} gated steps (gate={float(hill_gate):g}, floor={float(hill_slope_floor):g})"
            if ramp_t < 1.0 else ""
        )
    )
    heldout_desc = (
        f"{heldout_n // n_train_cases} fully random solvable layouts x {n_train_cases} active cases (10, 11)"
        if eval_layout == "random"
        else (
            f"fixed layout, each active case once"
            if eval_layout == "fixed"
            else f"jitter r={jitter}, {heldout_n // n_train_cases} layouts x {n_train_cases} active cases"
        )
    )
    print(
        f"Held-out switch test (P and S read A's channel; P = A and not B, S = A and B): {heldout_n} episodes, "
        f"{heldout_desc}. Train starts at stage={stage0}. "
        f"Start cases={start['acc']:.3f} (cases with every output right) balanced={start['bal_acc']:.3f} (per output) "
        f"(10={start['q10']:.2f} 11={start['q11']:.2f})."
    )
    status({
        "run": run_id,
        "status": "running",
        "gen": 0,
        "total": steps,
        "kind": "route",
        "logic": TASK,
        "layout": layout,
        "notes": f"route {run_id} TRANSISTOR ({grid_size}x{grid_size} {layout} stage={stage0})",
    })

    best_key = (-1.0, -1.0, float("-inf"))
    best_cases = 0.0  # fraction of cases fully right at the best checkpoint (what the viewer shows)
    best_path: Optional[str] = None
    t0 = time.time()
    os.makedirs(save_dir, exist_ok=True)
    last_stage_label = stage0
    fixed_gate = FixedLayoutGate(curriculum_solved_steps if use_curriculum else 0)
    random_steps = 0  # optimizer steps taken off the fixed layout; the energy cost ramps in over these

    try:
        for step in range(1, int(steps) + 1):
            if use_curriculum:
                train_layout, train_jitter, stage_label = curriculum_layout_at(
                    step, steps, fixed_frac=curriculum_fixed_frac,
                )
                if fixed_gate.done:
                    train_layout, train_jitter, stage_label = "random", 0, "random"
                step_batch = n_train_cases if train_layout == "fixed" else train_batch_size
            else:
                train_layout, train_jitter, stage_label = layout, int(jitter), layout
                step_batch = train_batch_size
            if stage_label != last_stage_label:
                print(f"Curriculum stage -> {stage_label} (step {step}/{steps})")
                last_stage_label = stage_label

            bits, targets, positions, port_positions = sample_routing_batch(
                step_batch, grid_size, device=device, layout=train_layout,
                route_steps=route_steps, jitter=train_jitter, cases=train_cases,
            )
            out = model(bits, positions, port_positions=port_positions, grid_size=grid_size)
            loss, bce_t = routing_loss(out, targets, fn_weight=float(fn_weight))
            cost_t = out["g_cost"].mean() if out.get("g_cost") is not None else None
            if cost_t is not None:
                loss = loss + float(g_cost) * cost_t
            energy_t = out["energy"].mean() if out.get("energy") is not None else None
            if train_layout != "fixed":
                random_steps += 1
            energy_w = float(energy_cost) * min(1.0, random_steps / max(1, int(energy_ramp_steps)))
            if energy_t is not None and energy_w > 0:
                loss = loss + energy_w * energy_t
            contrast_t, eff_t = port_contrast_loss(out, targets)
            if contrast_t is not None and contrast_cost > 0:
                loss = loss + float(contrast_cost) * contrast_t
            run_mod_t = out["run_mod"].mean() if out.get("run_mod") is not None else None
            if run_mod_t is not None:
                loss = loss + float(run_mod_cost) * run_mod_t
            settle_t = out["settle"].mean() if out.get("settle") is not None else None
            if settle_t is not None:
                loss = loss + float(settle_cost) * settle_t
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step, float(lr), lr_warmup_steps)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if ramp_t < 1.0:
                bal_now = balanced_ok(output_ok(out, targets), targets)
                ramp_bal = bal_now if ramp_bal is None else 0.9 * ramp_bal + 0.1 * bal_now
                if ramp_bal >= float(hill_gate):
                    ramp_t = min(1.0, ramp_t + 1.0 / max(1, int(hill_ramp_steps)))
                    apply_medium(ramp_t)
            if train_layout == "fixed" and fixed_gate.update(
                balanced_ok(output_ok(out, targets), targets) >= 1.0
            ):
                print(f"Fixed layout solved {fixed_gate.patience} steps in a row; switching to random layouts")

            should_eval = (step == 1) or (step % max(1, int(eval_every)) == 0) or (step == steps)
            if should_eval:
                train_bal = balanced_ok(output_ok(out, targets), targets)
                m = evaluate_routing(
                    model, n=heldout_n, grid_size=grid_size, layout=eval_layout,
                    jitter=jitter if eval_layout == "jitter" else 4, cases=train_cases,
                )
                score, bal, cov = m["acc"], m["bal_acc"], m["coverage"]
                print(
                    f"Step {step}/{steps} (ep {step * int(step_batch)})  stage={stage_label}  "
                    f"loss={loss.item():.3f}  train_bal={train_bal:.3f}  "
                    + (f"gcost={cost_t.item():.3f}  " if cost_t is not None else "")
                    + (f"energy={energy_t.item():.4f} (w={energy_w:.3g})  " if energy_t is not None else "")
                    + (f"contrast={contrast_t.item():.3f} eff={eff_t.item():.4f}  " if contrast_t is not None else "")
                    + (f"run_mod={run_mod_t.item():.3f}  " if run_mod_t is not None else "")
                    + (f"settle={settle_t.item():.5f}  " if settle_t is not None else "")
                    + f"| held-out[{eval_layout}]: "
                    f"cases={score:.3f} bal={bal:.3f} "
                    f"P={m['p_acc']:.2f} S={m['s_acc']:.2f} layouts={m['layouts_solved']:.2f} cov={cov:.3f} lat={m['latency']:.1f} "
                    f"peak on>={m['peak_on_min']:.3f} off<={m['peak_off_max']:.3f}  "
                    f"(10={m['q10']:.2f} 11={m['q11']:.2f})  "
                    f"medium t={ramp_t:.3f} n={model.hill_n:.2f} g_max={model.g_max:.2f} beacon_g={model.default_g:.2f}  "
                    f"{(time.time() - t0) / step:.2f}s/step"
                )
                train_loss = float(loss.item())
                status({
                    "run": run_id,
                    "status": "running",
                    "gen": step,
                    "total": steps,
                    "best": score,
                    "deps": cov,
                    "rmsd": m["bce"],
                    "train_loss": train_loss,
                    "pmin": score,
                    "pmax": score,
                    "kind": "route",
                    "layout": layout,
                    "stage": stage_label,
                    "default_g": model.default_g,
                    "a_init_g": model.a_init_g,
                    # hist: step, cases, heldout_bce, cov, pmin, pmax, q10, q11, train_loss
                    "hist_row": [
                        step, score, m["bce"], cov, score, score,
                        m["q10"], m["q11"],
                        train_loss,
                    ],
                    "notes": (
                        f"route {run_id} TRANSISTOR bal={bal:.2f} layouts={m['layouts_solved']:.2f} "
                        f"stage={stage_label} n={model.hill_n:.2f} g_max={model.g_max:.2f} beacon_g={model.default_g:.2f}"
                    ),
                })
                # Best = most layouts solved, then balanced accuracy, then the firing margin at P.
                key = (m["layouts_solved"], bal, m["peak_on_min"] - m["peak_off_max"])
                is_new_best = key > best_key
                if is_new_best or step == 1 or step % max(1, int(save_every)) == 0 or step == steps:
                    path = os.path.join(save_dir, f"route_{run_id}_gen{step}_{score:.4f}_cov{cov:.3f}.pt")
                    torch.save(
                        routing_blob_from_model(model, {"metrics": m, "step": step, "run": run_id,
                                                        "optimizer": optimizer.state_dict()}),
                        path,
                    )
                    if is_new_best:
                        best_key = key
                        best_cases = score
                        best_path = path
    finally:
        model.media.surrogate_beta = None
        # "best" is always the fraction of cases fully right (the same number the log calls cases).
        status({"status": "done", "best": best_cases, "notes": f"route {run_id}"})

    print(f"Best: cases {best_cases:.3f}  layouts solved {best_key[0]:.3f}  balanced {best_key[1]:.3f}  saved {best_path}")
    return best_path
