"""Wave transistor: a configuration CA sets A's baseline wires from terminal beacons during a
warmup; a run CA then reshapes A's channel live while the signals travel.

Physics (local, periodic 2D torus; every cell runs the same rules):
  1. Configuration (warmup_steps): P, A and B each fire a beacon on their own fixed channel; the
     configuration CA builds h_cfg, read once into A's baseline conductances and threshold.
  2. Run (route_steps): A (signal), B (gate) and a P marker fire on their own channels. The run CA
     updates every tick from all three and adds to A's baseline conductances and threshold. P
     reads A's channel: the output is A's wave itself arriving at P.

Training runs the real (sharp) medium forward and can use surrogate gradients backward; see
SurrogateActivation in media.py.

Task: P fires iff A AND NOT B. Layouts can be fixed (fixed_sites) or sampled per episode
(sample_layouts); the beacons tell the medium where each terminal is.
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


ARCH = "config_plus_run_ca_sink_v13"
TASK = "transistor"
BEACON_ROLES = ("P", "A", "B", "S")  # warmup beacon channels (configuration network input)
CHANNELS = ("A", "B", "P", "S")      # run channels: signal, control, output marker, sink marker


class WaveguideRouter(nn.Module):
    """Wave switch: a configuration CA sets A's baseline wires from terminal beacons during a
    warmup, then a run CA reshapes A's channel live while the signals travel. B decides whether
    A's signal goes to the output P or to the sink S.

    Episode (local, periodic 2D torus; every cell runs the same rules):
      1. Configuration (warmup_steps): P, A, B and S each fire a one-tick beacon on their own
         fixed isotropic channel. config_ca updates h_cfg every tick in every cell from
         [h_cfg, u_P, u_A, u_B, u_S]. Two 1x1 heads read h_cfg once into A's baseline wires:
             a_base (4 directional conductance logits), theta_base (threshold logit)
      2. Run (route_steps): at tick 0, A (signal) and/or B (control) fire on their own channels,
         and P and S fire marker pulses on two more. B's, P's and S's channels run on the plain
         default medium. Every tick, in every cell, the run CA updates h from
         [h, u_A, u_B, u_P, u_S] and its heads add to the baseline:
             g     = g_max * sigmoid(a_base + g_head(h))
             theta = theta_min + (theta_max - theta_min) * sigmoid(theta_base + theta_head(h))
         P and S both read A's channel: the outputs are A's wave itself arriving there.

    The run CA is the single-CA design that solved the fixed-layout transistor; the configuration
    network supplies the baseline it used to take from the default medium. Fresh models start at
    the default medium (config heads biased to it, run heads biased to 0); nothing is frozen.

    Task: P fires iff A AND NOT B; S fires iff A AND B (B routes A's signal to the sink instead of
    the output). Every case where A fires has somewhere A's wave must arrive.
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
        default_g: float = 0.65,
        default_theta: float = 0.50,
        event_threshold: float = 0.5,
        ca_residual_scale: float = 0.1,
        final_sharpness: float = 12.0,
        use_checkpoint: bool = True,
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
        self.default_theta = float(default_theta)
        self.event_threshold = float(event_threshold)
        self.ca_residual_scale = float(ca_residual_scale)
        self.final_sharpness = float(final_sharpness)
        self.use_checkpoint = bool(use_checkpoint)

        self.media = ExcitableMediaSimulator(sharpness=self.final_sharpness)
        self.default_logit = float(torch.logit(torch.tensor(self.default_g / self.g_max)))
        frac = (self.default_theta - self.theta_min) / (self.theta_max - self.theta_min)
        self.default_theta_logit = float(torch.logit(torch.tensor(frac)))

        # Network 1: configuration CA (warmup, beacons) and A's baseline-wire heads.
        self.config_ca = HiddenCA(
            n_in=len(BEACON_ROLES), hidden_dim=self.hidden_dim, mlp_dim=self.mlp_dim,
            residual_scale=self.ca_residual_scale,
        )
        self.cfg_g_head = nn.Conv2d(self.hidden_dim, 4, kernel_size=1)
        self.cfg_theta_head = nn.Conv2d(self.hidden_dim, 1, kernel_size=1)
        with torch.no_grad():
            self.cfg_g_head.bias.fill_(self.default_logit)
            self.cfg_theta_head.bias.fill_(self.default_theta_logit)

        # Network 2: run CA (the single-CA design) and its heads, added to the baseline.
        self.ca = HiddenCA(
            n_in=len(CHANNELS), hidden_dim=self.hidden_dim, mlp_dim=self.mlp_dim,
            residual_scale=self.ca_residual_scale,
        )
        self.g_head = nn.Conv2d(self.hidden_dim, 4, kernel_size=1)
        self.theta_head = nn.Conv2d(self.hidden_dim, 1, kernel_size=1)
        with torch.no_grad():
            self.g_head.bias.zero_()
            self.theta_head.bias.zero_()

        self.decoder = OutputDecoder(eval_start_frac=0.0, event_threshold=self.event_threshold)
        self.eval_start_frac = 0.0
        self.unroll_steps = self.route_steps
        self._weights_loaded = False

    def spec(self) -> Dict[str, object]:
        return {
            "task": TASK,
            "arch": ARCH,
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
            "default_theta": self.default_theta,
            "event_threshold": self.event_threshold,
            "ca_residual_scale": self.ca_residual_scale,
            "final_sharpness": self.final_sharpness,
        }

    def set_sharpness(self, value: Optional[float] = None) -> None:
        """Medium sharpness for experiments; None restores final_sharpness."""
        self.media.set_sharpness(self.final_sharpness if value is None else float(value))

    def baseline(self, h_cfg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """A's baseline wires from the configuration state: a_base (B, 1, 4, H, W), theta_base logit (B, 1, H, W)."""
        B, _, H, W = h_cfg.shape
        return self.cfg_g_head(h_cfg).view(B, 1, 4, H, W), self.cfg_theta_head(h_cfg)

    def field(self, h: torch.Tensor, a_base: torch.Tensor, th_base: torch.Tensor):
        """A's channel now: logits a, conductance g (B, 1, 4, H, W), threshold theta (B, 1, H, W)."""
        B, _, H, W = h.shape
        a = a_base + self.g_head(h).view(B, 1, 4, H, W)
        theta = self.theta_min + (self.theta_max - self.theta_min) * torch.sigmoid(th_base + self.theta_head(h))
        return a, self.g_max * torch.sigmoid(a), theta

    def encode_beacons(self, port_positions, input_positions, grid_size, device):
        """(B, 4, H, W) one-tick warmup beacons at P, A, B and S, each on its own channel."""
        p_pos, s_pos = split_ports(port_positions.to(device=device, dtype=torch.long), grid_size)
        inp = input_positions.to(device=device, dtype=torch.long)
        pos = torch.stack([p_pos, inp[:, 0], inp[:, 1], s_pos], dim=1)  # (B, 4, 2)
        ones = torch.ones((pos.shape[0], len(BEACON_ROLES)), device=device, dtype=torch.float32)
        return InputEncoder(self.pulse_radius).encode_batch(ones, pos, grid_size).to(device)

    def encode_inputs(self, bits, positions, grid_size, device, port_positions=None):
        """(B, 4, H, W) run pulses: A and B on channels 0 and 1 (per bits); P's and S's markers on
        channels 2 and 3 when port_positions is given (they fire once, at the start of every run)."""
        pos = positions.to(device=device, dtype=torch.long)
        enc_ab = InputEncoder(self.pulse_radius).encode_batch(bits.to(device), pos, grid_size).to(device)
        if port_positions is None:
            markers = torch.zeros_like(enc_ab)
        else:
            p_pos, s_pos = split_ports(port_positions.to(device=device, dtype=torch.long), grid_size)
            ones = torch.ones((p_pos.shape[0], 2), device=device, dtype=torch.float32)
            markers = InputEncoder(self.pulse_radius).encode_batch(ones, torch.stack([p_pos, s_pos], dim=1), grid_size).to(device)
        return torch.cat([enc_ab, markers], dim=1)

    def _beacon_step(self, h_cfg, u_b, r_b, pulse_b):
        """One configuration tick: beacons advance on the default medium, config_ca updates h_cfg."""
        B, C, H, W = u_b.shape
        g_iso = u_b.new_full((B, C, 4, H, W), self.default_g)
        th_iso = u_b.new_full((B, C, H, W), self.default_theta)
        u_b_next, r_b_next = self.media.step_input(u_b, r_b, g_iso, th_iso, pulse=pulse_b)
        return self.config_ca(h_cfg, u_b_next, stochastic_mask=False), u_b_next, r_b_next

    def _configure(self, port_positions, input_positions, grid_size, device, steps, do_ckpt=False):
        """Run the beacon warmup; returns A's baseline wires (a_base, theta_base logit)."""
        beacons0 = self.encode_beacons(port_positions, input_positions, grid_size, device)
        no_beacon = torch.zeros_like(beacons0)
        B, _, H, W = beacons0.shape
        h_cfg = torch.zeros((B, self.hidden_dim, H, W), device=device)
        u_b = torch.zeros_like(beacons0)
        r_b = torch.zeros_like(beacons0)
        for t in range(steps):
            bb = beacons0 if t == 0 else no_beacon
            if do_ckpt:
                h_cfg, u_b, r_b = checkpoint(self._beacon_step, h_cfg, u_b, r_b, bb, use_reentrant=False)
            else:
                h_cfg, u_b, r_b = self._beacon_step(h_cfg, u_b, r_b, bb)
        return self.baseline(h_cfg)

    def _tick(self, h, u, r, pulse, a_base, th_base):
        """One run tick: A's channel on the current field, B and P on the default medium; then the
        run CA updates h everywhere from all three channels."""
        _, g_a, theta_a = self.field(h, a_base, th_base)
        B, _, _, H, W = g_a.shape
        n_other = len(CHANNELS) - 1
        g = torch.cat([g_a, g_a.new_full((B, n_other, 4, H, W), self.default_g)], dim=1)
        th = torch.cat([theta_a, theta_a.new_full((B, n_other, H, W), self.default_theta)], dim=1)
        u_next, r_next, drive = self.media.step_input_with_drive(u, r, g, th, pulse=pulse)
        return self.ca(h, u_next, stochastic_mask=False), u_next, r_next, drive[:, :1]

    def _state_fields(self, h, a_base, th_base):
        a, g, theta = self.field(h, a_base, th_base)
        B, _, H, W = h.shape
        mod = self.g_head(h).view(B, 1, 4, H, W).mean(dim=2)  # run CA's mean logit shift from the baseline
        return {"h": h, "a_base": a_base, "th_base": th_base, "g": g, "theta": theta,
                "g_dir": self.g_max * torch.sigmoid(a_base), "mod": mod}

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

        # Phase 2: run (the single-CA design on top of the baseline).
        pulse0 = self.encode_inputs(bits, positions, (H, W), device, port_positions=port_positions)
        no_pulse = torch.zeros_like(pulse0)
        h = torch.zeros((B, self.hidden_dim, H, W), device=device)
        u = torch.zeros((B, len(CHANNELS), H, W), device=device)
        r = torch.zeros_like(u)
        u_steps: List[torch.Tensor] = []
        drive_peak: Optional[torch.Tensor] = None
        mod_min: Optional[torch.Tensor] = None
        mod_max: Optional[torch.Tensor] = None
        for t in range(T):
            pulse = pulse0 if t == 0 else no_pulse
            if do_ckpt:
                h, u, r, drive = checkpoint(self._tick, h, u, r, pulse, a_base, th_base, use_reentrant=False)
            else:
                h, u, r, drive = self._tick(h, u, r, pulse, a_base, th_base)
            u_steps.append(u[:, :1])  # P and S read A's channel only
            drive_peak = drive if drive_peak is None else torch.maximum(drive_peak, drive)
            with torch.no_grad():
                mod_t = self.g_head(h).mean(dim=1, keepdim=True)
                mod_min = mod_t if mod_min is None else torch.minimum(mod_min, mod_t)
                mod_max = mod_t if mod_max is None else torch.maximum(mod_max, mod_t)

        fields = self._state_fields(h, a_base, th_base)
        u_trace = torch.stack(u_steps, dim=1)  # (B, T, 1, H, W): A's channel
        dec_p = self.decoder.decode(crop_port(u_trace, p_port), eval_start=0)
        dec_s = self.decoder.decode(crop_port(u_trace, s_port), eval_start=0)
        # Each readout is (B, 1); stack them as (B, 2) = (P, S).
        decoded = {k: torch.cat([dec_p[k], dec_s[k]], dim=1) for k in ("logits", "smooth_peak", "hard_peak", "active", "latency")}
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


def sample_routing_batch(
    batch_size: int,
    grid_size: int | Tuple[int, int] = 64,
    *,
    seed: Optional[int] = None,
    device: Optional[torch.device] = None,
    layout: str = "fixed",
    route_steps: int = 96,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample balanced (00, 10, 01, 11) switch episodes; targets (B, 2) = (P: A and not B,
    S: A and B). port_positions is (B, 2, 2) = (P, S).

    layout="fixed": every episode uses fixed_sites, cases in (00, 10, 01, 11) order.
    layout="random": batch_size // 4 random layouts (sample_layouts), each run on all four
    input cases, so accuracy can be read per layout. batch_size must be a multiple of 4.
    """
    gen = torch.Generator()
    if seed is not None:
        gen.manual_seed(int(seed))
    else:
        gen.seed()

    quads = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float32)
    if layout == "random":
        if int(batch_size) % 4:
            raise ValueError("random layouts need batch_size divisible by 4")
        n_layouts = int(batch_size) // 4
        lay_pos, lay_port = sample_layouts(n_layouts, grid_size, generator=gen, route_steps=route_steps)
        bits = quads.repeat(n_layouts, 1)
        positions = lay_pos.repeat_interleave(4, dim=0)
        port_positions = lay_port.repeat_interleave(4, dim=0)
    elif layout == "fixed":
        # Cases stay in (00, 10, 01, 11) order so each group of 4 is one complete case set and
        # per-layout metrics mean "all four cases right" here too.
        reps = (int(batch_size) + 3) // 4
        bits = quads.repeat(reps, 1)[:batch_size]
        a_pos, b_pos, p_pos = fixed_sites(grid_size)
        positions = torch.tensor([a_pos, b_pos], dtype=torch.long).view(1, 2, 2).repeat(int(batch_size), 1, 1)
        port_positions = torch.tensor([[p_pos, fixed_sink(grid_size)]], dtype=torch.long).repeat(int(batch_size), 1, 1)
    else:
        raise ValueError(f"layout must be 'fixed' or 'random', got {layout!r}")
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


def arrival_slack(
    out: Dict[str, object],
    targets: torch.Tensor,
    *,
    arrival_on: float = 0.95,
    arrival_off: float = 0.05,
) -> float:
    """Worst arrival margin in the batch (>= 0 means every episode clears it): firing episodes
    need P's smooth peak >= arrival_on, silent ones <= arrival_off."""
    with torch.no_grad():
        peak = out["smooth_peak"].view(-1)
        tgt = targets.to(peak.device).view(-1) > 0.5
        slack = float("inf")
        if bool(tgt.any()):
            slack = min(slack, float((peak[tgt] - float(arrival_on)).min()))
        if bool((~tgt).any()):
            slack = min(slack, float((float(arrival_off) - peak[~tgt]).min()))
        return slack


def routing_loss(
    out: Dict[str, object],
    targets: torch.Tensor,
    *,
    cov_lambda: float = 0.0,
    coverage_target: float = 0.15,
    drive_margin: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Class-balanced BCE on whether P fires, plus a coverage term.

    BCE over every output (P and S): each class (fire / stay silent) contributes half, so "always
    silent" is no better than chance. Coverage: on episodes where some output should fire and
    coverage is above coverage_target, penalise each
    cell's peak drive on A's channel above -drive_margin (the drive is linear in conductance and
    threshold, so it has a gradient even where the wave saturates). cov_lambda comes from
    CoverageMultiplier: it grows while P's arrival margins hold and is halved when they slip.
    Returns (loss, plain unweighted BCE for logging).
    """
    logits = out["logits"]
    tgt = targets.to(logits.device, logits.dtype)
    per = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
    pos = tgt > 0.5
    parts = [per[m].mean() for m in (pos, ~pos) if bool(m.any())]
    loss = sum(parts) / len(parts)
    drive_peak = out.get("drive_peak")
    if cov_lambda > 0.0 and drive_peak is not None:
        t = pos.view(pos.shape[0], -1).any(dim=1).to(logits.dtype)  # episodes where some output fires
        over = (out["coverage"].detach() > float(coverage_target)).to(logits.dtype)
        excess = F.relu(drive_peak + float(drive_margin)).mean(dim=(-3, -2, -1))
        loss = loss + float(cov_lambda) * (t * over * excess).sum() / t.sum().clamp(min=1.0)
    return loss, per.mean()


class CoverageMultiplier:
    """Self-adjusting coverage weight: += up per step while the arrival margins hold, *= down on
    any step they slip, capped at max_value."""

    def __init__(self, up: float = 0.002, down: float = 0.5, max_value: float = 1.0):
        self.up, self.down, self.max_value = float(up), float(down), float(max_value)
        self.value = 0.0

    def update(self, slack: float) -> float:
        if slack >= 0.0:
            self.value = min(self.max_value, self.value + self.up)
        else:
            self.value *= self.down
        return self.value


@torch.no_grad()
def evaluate_routing(
    model: WaveguideRouter,
    *,
    n: int = HELDOUT_N,
    grid_size: int | Tuple[int, int] = 64,
    seed: int = HELDOUT_SEED,
    batch_size: int = 16,
    layout: str = "fixed",
) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    train_sharpness = float(model.media.sharpness)
    model.set_sharpness(None)  # always judge the real (sharp) medium
    device = next(model.parameters()).device

    bits_all, targets_all, pos_all, port_all = sample_routing_batch(
        n, grid_size, seed=seed, device=device, layout=layout, route_steps=model.route_steps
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
        bce = F.binary_cross_entropy_with_logits(out["logits"], tgt.to(out["logits"].dtype))
        bce_sum += float(bce.item()) * (end - start)
        active = out["active"]                      # (b, 2) = (P, S)
        out_ok = (active == tgt).to(torch.float32)  # per output
        out_ok_list.append(out_ok)
        ok_list.append(out_ok.min(dim=1).values)    # episode right = both outputs right
        fire = tgt > 0.5
        peak = out["smooth_peak"]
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
        # Fraction of layouts with all four cases right (episodes come in groups of 4 per layout
        # for layout="random"; for the fixed layout this is just "all episodes right").
        "layouts_solved": float(ok.view(-1, 4).min(dim=1).values.mean().item()) if ok.numel() % 4 == 0 else float(ok.min().item()),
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
    if spec.get("arch") != ARCH:
        raise ValueError(
            f"checkpoint architecture {spec.get('arch', 'pre-v3')!r} is not {ARCH!r}; "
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
        default_theta=spec.get("default_theta", 0.50),
        event_threshold=spec.get("event_threshold", 0.5),
        ca_residual_scale=spec.get("ca_residual_scale", 0.1),
        final_sharpness=spec.get("final_sharpness", 12.0),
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
    layout: str = "fixed",
    surrogate_beta: Optional[float] = None,
    surrogate_height: float = 0.3,
    lr_warmup_steps: int = 50,
    coverage_target: float = 0.15,
    arrival_on: float = 0.95,
    arrival_off: float = 0.05,
    drive_margin: float = 0.1,
    cov_lambda_up: float = 0.002,
    cov_lambda_down: float = 0.5,
    cov_lambda_max: float = 1.0,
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
    """
    status = status_writer or (lambda update: None)
    run_id = run_id or uuid.uuid4().hex[:4]
    seed_int = int(run_id, 16) if all(c in "0123456789abcdef" for c in run_id.lower()) else 0
    torch.manual_seed(seed_int)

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
    ).to(device)
    seed_optimizer = None
    if seed_path and os.path.isfile(seed_path):
        try:
            blob = torch.load(seed_path, map_location=device, weights_only=False)
            if isinstance(blob, dict) and blob.get("_waveguide_router"):
                loaded = routing_model_from_blob(blob, device=device)
                model.load_state_dict(loaded.state_dict(), strict=True)
                seed_optimizer = blob.get("optimizer")
                print(f"Warm-starting WaveguideRouter from {seed_path}")
        except Exception as e:
            print(f"Skipping warm-start from {seed_path}: {e}")

    model.train()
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
    multiplier = CoverageMultiplier(up=cov_lambda_up, down=cov_lambda_down, max_value=cov_lambda_max)

    if layout == "fixed":
        # The fixed layout has only four distinct episodes (one per case) and the medium is
        # deterministic, so larger batches or held-out sets just repeat them: use each case once.
        batch_size, heldout_n = 4, 4
    start = evaluate_routing(model, n=heldout_n, grid_size=grid_size, layout=layout)
    print(
        f"Wave transistor {run_id}: config + run CA ({ARCH}) layout={layout} grid={grid_size}x{grid_size} "
        f"hidden={hidden_dim} warmup={warmup_steps} route={route_steps} steps={steps} batch={batch_size} "
        f"lr={lr:g} (warmup {lr_warmup_steps} steps, optimizer {'restored' if seed_optimizer is not None else 'fresh'}) sharpness={model.final_sharpness:g} "
        f"gradients={'surrogate beta=%g height=%g' % (surrogate_beta, surrogate_height) if surrogate_beta is not None else 'exact'} "
        f"loss=class-balanced BCE + coverage (target {coverage_target:g}, lambda while arrival >= {arrival_on:g} / <= {arrival_off:g}) "
        f"device={device}"
    )
    print(
        f"Held-out switch test (P and S read A's channel; P = A and not B, S = A and B): {heldout_n} episodes, "
        f"{'%d fully random solvable layouts x 4 cases' % (heldout_n // 4) if layout == 'random' else 'fixed layout, each case once'}. "
        f"Start cases={start['acc']:.3f} (cases with every output right) balanced={start['bal_acc']:.3f} (per output) "
        f"(00={start['q00']:.2f} 10={start['q10']:.2f} 01={start['q01']:.2f} 11={start['q11']:.2f})."
    )
    status({
        "run": run_id,
        "status": "running",
        "gen": 0,
        "total": steps,
        "kind": "route",
        "logic": TASK,
        "notes": f"route {run_id} TRANSISTOR surrogate ({grid_size}x{grid_size} {layout})",
    })

    best_key = (-1.0, -1.0, float("-inf"))
    best_cases = 0.0  # fraction of cases fully right at the best checkpoint (what the viewer shows)
    best_path: Optional[str] = None
    t0 = time.time()
    os.makedirs(save_dir, exist_ok=True)

    try:
        for step in range(1, int(steps) + 1):
            bits, targets, positions, port_positions = sample_routing_batch(
                batch_size, grid_size, device=device, layout=layout, route_steps=route_steps
            )
            out = model(bits, positions, port_positions=port_positions, grid_size=grid_size)
            cov_lambda = multiplier.update(arrival_slack(out, targets, arrival_on=arrival_on, arrival_off=arrival_off))
            loss, bce_t = routing_loss(out, targets, cov_lambda=cov_lambda, coverage_target=coverage_target,
                                       drive_margin=drive_margin)
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step, float(lr), lr_warmup_steps)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            should_eval = (step == 1) or (step % max(1, int(eval_every)) == 0) or (step == steps)
            if should_eval:
                train_bal = balanced_accuracy(out["active"], targets)
                m = evaluate_routing(model, n=heldout_n, grid_size=grid_size, layout=layout)
                score, bal, cov = m["acc"], m["bal_acc"], m["coverage"]
                print(
                    f"Step {step}/{steps} (ep {step * int(batch_size)})  loss={loss.item():.3f}  "
                    f"train_bal={train_bal:.3f}  | held-out: cases={score:.3f} bal={bal:.3f} "
                    f"P={m['p_acc']:.2f} S={m['s_acc']:.2f} layouts={m['layouts_solved']:.2f} cov={cov:.3f} lat={m['latency']:.1f} "
                    f"peak on>={m['peak_on_min']:.3f} off<={m['peak_off_max']:.3f}  lambda={cov_lambda:.3f}  "
                    f"(00={m['q00']:.2f} 10={m['q10']:.2f} 01={m['q01']:.2f} 11={m['q11']:.2f})  "
                    f"{(time.time() - t0) / step:.2f}s/step"
                )
                status({
                    "run": run_id,
                    "status": "running",
                    "gen": step,
                    "total": steps,
                    "best": score,
                    "deps": cov,
                    "rmsd": m["bce"],
                    "pmin": score,
                    "pmax": score,
                    "kind": "route",
                    "hist_row": [
                        step, score, m["bce"], cov, score, score,
                        m["q00"], m["q10"], m["q01"], m["q11"],
                    ],
                    "notes": f"route {run_id} TRANSISTOR bal={bal:.2f} layouts={m['layouts_solved']:.2f}",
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
