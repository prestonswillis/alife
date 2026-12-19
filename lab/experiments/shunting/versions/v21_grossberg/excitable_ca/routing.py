"""Wave transistor: config CA learns spatial Grossberg medium parameters; runtime is one shared field.

Physics (local, periodic 2D torus; every cell runs the same rules):
  1. Configuration (warmup_steps): P, A, B and S each fire a held beacon on their own channel
     over a bright isotropic medium; config_ca builds h_cfg, read once into frozen directional
     conductances g and leak theta (port geometry lives in that baseline).
  2. Run (route_steps): single shared potential u on the Grossberg on-center/off-surround ODE.
     A and B pulses inject into the same channel and interact only through the medium. No
     runtime CA. P/S are readout windows on that shared u. Binary fire/silent only at ports.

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

# Tasks. transistor: inputs (A, B); divert A's signal to S iff B. xor: inputs (A, B, C); divert iff B XOR C.
# A is always the signal; P = A AND NOT divert, S = A AND divert.
TASK_INPUTS: Dict[str, Tuple[str, ...]] = {"transistor": ("A", "B"), "xor": ("A", "B", "C")}


def task_targets(task: str, bits: torch.Tensor) -> torch.Tensor:
    """(N, 2) targets (P, S) for input bits (N, n_inputs)."""
    a = bits[:, 0] > 0.5
    divert = bits[:, 1] > 0.5
    if task == "xor":
        divert = divert ^ (bits[:, 2] > 0.5)
    elif task != "transistor":
        raise ValueError(f"unknown task {task!r}")
    return torch.stack([a & ~divert, a & divert], dim=1).to(torch.float32)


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


ARCH = "config_grossberg_shared_channel_v21"
TASK = "transistor"
BEACON_ROLES = ("P", "A", "B", "S")  # warmup beacon channels (configuration network input)
CHANNELS = ("U",)                    # single shared runtime potential (A and B inject here)
N_RUN_CHANNELS = 1


class WaveguideRouter(nn.Module):
    """Wave switch: config CA learns Grossberg medium parameters; runtime is one shared field.

    Episode (local, periodic 2D torus; every cell runs the same rules):
      1. Configuration (warmup_steps): held P/A/B/S beacons; config_ca → frozen g (4-dir) and
         theta. That baseline owns port geometry.
      2. Run (route_steps): single u on the Grossberg OCOS ODE. A and B pulses sum onto the
         same channel. No runtime CA. P and S read that shared u.

    Fresh models: cfg_g_head biased to mid a_init_g; beacons use bright default_g.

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
        default_g: float = 0.65,  # bright isotropic medium for config beacons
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
        shunt_k: float = 0.0,  # off-surround inhibitory amplitude (E_inh=0); 0 = brief
        shunt_radius: int = 3,  # Grossberg wider inhibitory surround (Chebyshev extent)
        shunt_sigma: float = 1.5,  # Gaussian sigma of the off-surround kernel
        shunt_exclude_radius: int = 1,  # zero surround weights inside on-center neighbourhood
        center_k: float = 0.0,  # recurrent on-center self-excitation conductance
        shunt_signal: str = "identity",  # "identity" | "square" (faster-than-linear)
        grossberg_dt: float = 1.0,  # ODE integration duration per medium tick
        task: str = TASK,
    ):
        super().__init__()
        if task not in TASK_INPUTS:
            raise ValueError(f"task must be one of {sorted(TASK_INPUTS)}, got {task!r}")
        self.task = task
        self.logic = task
        self.inputs = TASK_INPUTS[task]                 # logical inputs (A, B[, C]); runtime shares one u
        self.beacons = ("P",) + self.inputs + ("S",)    # configuration beacon channels
        self.n_run_channels = N_RUN_CHANNELS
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
        self.shunt_k = float(shunt_k)
        self.shunt_radius = int(shunt_radius)
        self.shunt_sigma = float(shunt_sigma)
        self.shunt_exclude_radius = int(shunt_exclude_radius)
        self.center_k = float(center_k)
        self.shunt_signal = str(shunt_signal)
        self.grossberg_dt = float(grossberg_dt)
        # Training-only: exponent of the conductance cost mean((g/g_max)^gamma) tracked over the run (None = off).
        self.g_cost_gamma: Optional[float] = None

        self.media = ExcitableMediaSimulator(
            sharpness=self.final_sharpness,
            shunt_k=self.shunt_k,
            shunt_radius=self.shunt_radius,
            shunt_sigma=self.shunt_sigma,
            shunt_exclude_radius=self.shunt_exclude_radius,
            center_k=self.center_k,
            signal=self.shunt_signal,
            dt=self.grossberg_dt,
        )
        self.default_logit = float(torch.logit(torch.tensor(self.a_init_g / self.g_max)))
        frac = (self.default_theta - self.theta_min) / (self.theta_max - self.theta_min)
        self.default_theta_logit = float(torch.logit(torch.tensor(frac)))

        # Configuration CA (warmup beacons) → frozen spatial g and theta for the shared run field.
        self.config_ca = HiddenCA(
            n_in=len(self.beacons), hidden_dim=self.hidden_dim, mlp_dim=self.mlp_dim,
            residual_scale=self.ca_residual_scale,
            zero_init_output=False,
        )
        self.cfg_g_head = nn.Conv2d(self.hidden_dim, 4, kernel_size=1)
        self.cfg_theta_head = nn.Conv2d(self.hidden_dim, 1, kernel_size=1)
        with torch.no_grad():
            self.cfg_g_head.bias.fill_(self.default_logit)
            self.cfg_theta_head.bias.fill_(self.default_theta_logit)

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
            "task": self.task,
            "arch": ARCH,
            "beacons": list(self.beacons),
            "channels": list(CHANNELS),
            "inputs": list(self.inputs),
            "n_run_channels": self.n_run_channels,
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
            "shunt_k": self.shunt_k,
            "shunt_radius": self.shunt_radius,
            "shunt_sigma": self.shunt_sigma,
            "shunt_exclude_radius": self.shunt_exclude_radius,
            "center_k": self.center_k,
            "shunt_signal": self.shunt_signal,
            "grossberg_dt": self.grossberg_dt,
        }

    def set_sharpness(self, value: Optional[float] = None) -> None:
        """Medium sharpness for experiments; None restores final_sharpness."""
        self.media.set_sharpness(self.final_sharpness if value is None else float(value))

    def set_default_g(self, value: float, *, rebias_cfg: bool = False) -> None:
        """Set the bright isotropic medium used by config beacons.

        Does not touch cfg_g_head: shared-field prior stays at a_init_g. rebias_cfg is ignored
        (kept for call-site compatibility).
        """
        del rebias_cfg
        g = float(min(max(value, 1e-4), self.g_max - 1e-4))
        self.default_g = g

    def set_a_init_g(self, value: float, *, rebias_cfg: bool = True) -> None:
        """Set cfg_g_head prior (isotropic floor for the shared run field)."""
        g = float(min(max(value, 1e-4), self.g_max - 1e-4))
        self.a_init_g = g
        self.default_logit = float(torch.logit(torch.tensor(g / self.g_max)))
        if rebias_cfg:
            with torch.no_grad():
                self.cfg_g_head.bias.fill_(self.default_logit)

    def baseline(self, h_cfg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Frozen medium params from config: a_base (B, 1, 4, H, W), theta_base logit (B, 1, H, W)."""
        B, _, H, W = h_cfg.shape
        return self.cfg_g_head(h_cfg).view(B, 1, 4, H, W), self.cfg_theta_head(h_cfg)

    def field(self, a_base: torch.Tensor, th_base: torch.Tensor):
        """Shared-channel conductances g (B, 1, 4, H, W) and threshold theta (B, 1, H, W)."""
        theta = self.theta_min + (self.theta_max - self.theta_min) * torch.sigmoid(th_base)
        return a_base, self.g_max * torch.sigmoid(a_base), theta

    def encode_beacons(self, port_positions, input_positions, grid_size, device):
        """(B, len(beacons), H, W) held warmup beacons at P, the inputs and S, each on its own channel."""
        p_pos, s_pos = split_ports(port_positions.to(device=device, dtype=torch.long), grid_size)
        inp = input_positions.to(device=device, dtype=torch.long)
        pos = torch.stack([p_pos, *inp.unbind(dim=1), s_pos], dim=1)  # (B, len(beacons), 2)
        ones = torch.ones((pos.shape[0], len(self.beacons)), device=device, dtype=torch.float32)
        return InputEncoder(self.pulse_radius).encode_batch(ones, pos, grid_size).to(device)

    def encode_inputs(self, bits, positions, grid_size, device, port_positions=None):
        """(B, 1, H, W) shared-channel pulse: A and B (and C) summed onto one field."""
        del port_positions
        pos = positions.to(device=device, dtype=torch.long)
        multi = InputEncoder(self.pulse_radius).encode_batch(bits.to(device), pos, grid_size).to(device)
        return multi.sum(dim=1, keepdim=True)

    def _beacon_step(self, h_cfg, u_b, r_b, pulse_b):
        """One configuration tick: held beacons on the default medium, config_ca updates h_cfg."""
        B, C, H, W = u_b.shape
        g_iso = u_b.new_full((B, C, 4, H, W), self.default_g)
        th_iso = u_b.new_full((B, C, H, W), self.default_theta)
        u_b_next, r_b_next = self.media.step_input(u_b, r_b, g_iso, th_iso, pulse=pulse_b)
        return self.config_ca(h_cfg, u_b_next, stochastic_mask=False), u_b_next, r_b_next

    def _configure(self, port_positions, input_positions, grid_size, device, steps, do_ckpt=False):
        """Run the beacon warmup; returns frozen g-logits and theta-logits for the shared field."""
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

    def _tick(self, u, r, pulse, g, theta):
        """One Grossberg ODE tick on the shared channel with frozen config g/theta."""
        u_next, r_next, drive = self.media.step_input_with_drive(u, r, g, theta, pulse=pulse)
        return u_next, r_next, drive

    def _state_fields(self, a_base, th_base, *, device=None, dtype=None, batch_size=None, grid_hw=None):
        a, g, theta = self.field(a_base, th_base)
        # a_base: (B, 1, 4, H, W)
        B, _, _, H, W = a_base.shape
        # Placeholder h/mod kept for viewer snapshot compatibility (no runtime CA).
        if device is None:
            device = a_base.device
        if dtype is None:
            dtype = a_base.dtype
        h = torch.zeros((B, self.hidden_dim, H, W), device=device, dtype=dtype)
        mod = torch.zeros((B, 1, H, W), device=device, dtype=dtype)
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
        """State after configuration, before run tick 0: frozen g/theta, empty shared u."""
        if isinstance(grid_size, int):
            H = W = int(grid_size)
        else:
            H, W = int(grid_size[0]), int(grid_size[1])
        if device is None:
            device = next(self.parameters()).device
        B = int(batch_size)
        _, _, p_pos = fixed_sites((H, W))
        if port_positions is None:
            port_positions = torch.tensor([[p_pos, fixed_sink((H, W))]] * B, dtype=torch.long)
        if input_positions is None:
            input_positions = torch.tensor([fixed_inputs((H, W), self.task)] * B, dtype=torch.long)
        port_positions = port_positions.to(device=device, dtype=torch.long)
        a_base, th_base = self._configure(port_positions, input_positions, (H, W), device, self.warmup_steps)
        zero_u = torch.zeros((B, self.n_run_channels, H, W), device=device, dtype=dtype)
        return {"u": zero_u.clone(), "r": zero_u.clone(), **self._state_fields(a_base, th_base, device=device, dtype=dtype)}

    def step_state(
        self,
        state: Dict[str, torch.Tensor],
        pulse: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Advance one run tick (shared-channel pulse from encode_inputs while bits are on)."""
        u = state["u"]
        if pulse is None:
            pulse = torch.zeros_like(u)
        _, g, theta = self.field(state["a_base"], state["th_base"])
        u_next, r_next, _ = self._tick(u, state["r"], pulse, g, theta)
        return {"u": u_next, "r": r_next, **self._state_fields(state["a_base"], state["th_base"])}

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

        # Phase 1: configuration → frozen shared-field g/theta.
        a_base, th_base = self._configure(port_positions, positions, (H, W), device, Tw, do_ckpt=do_ckpt)
        _, g, theta = self.field(a_base, th_base)

        # Phase 2: shared Grossberg field; A and B held as summed sources.
        pulse = self.encode_inputs(bits, positions, (H, W), device)
        u = torch.zeros((B, self.n_run_channels, H, W), device=device)
        r = torch.zeros_like(u)
        u_steps: List[torch.Tensor] = []
        drive_peak: Optional[torch.Tensor] = None
        g_cost: Optional[torch.Tensor] = None
        if self.g_cost_gamma is not None:
            # g is frozen for the run; cost is constant across ticks.
            g_cost = (g / self.g_max).pow(self.g_cost_gamma).mean(dim=(1, 2, 3, 4)) * float(T)
        for _ in range(T):
            if do_ckpt:
                u, r, drive = checkpoint(self._tick, u, r, pulse, g, theta, use_reentrant=False)
            else:
                u, r, drive = self._tick(u, r, pulse, g, theta)
            u_steps.append(u)
            drive_peak = drive if drive_peak is None else torch.maximum(drive_peak, drive)

        fields = self._state_fields(a_base, th_base)
        u_trace = torch.stack(u_steps, dim=1)  # (B, T, 1, H, W) shared channel
        dec_p = self.decoder.decode(crop_port(u_trace, p_port), eval_start=0)
        dec_s = self.decoder.decode(crop_port(u_trace, s_port), eval_start=0)
        decoded = {k: torch.cat([dec_p[k], dec_s[k]], dim=1) for k in ("logits", "smooth_peak", "hard_peak", "active", "latency")}
        coverage = u_trace.amax(dim=1).mean(dim=(-3, -2, -1))
        zero_mod = u.new_zeros((B, 1, H, W))

        result: Dict[str, object] = {
            **decoded,
            "u_trace": u_trace,
            "coverage": coverage,
            "drive_peak": drive_peak,
            "mod_min": zero_mod,
            "mod_max": zero_mod,
            "port_positions": port_positions,
            "g": fields["g"],
            "g_cost": None if g_cost is None else g_cost / max(1, T),
            "g_dir": fields["g_dir"],
            "theta": fields["theta"],
            "final_state": {"u": u, "r": r, **fields},
        }
        if record_fields:
            result["history"] = {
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


def fixed_inputs(grid_size: int | Tuple[int, int], task: str = TASK) -> List[Tuple[int, int]]:
    """Fixed input sites for a task: [A, B] from fixed_sites, plus for xor C mirrored to B across A's wire.
    On a 64x64 grid C = (35, 16)."""
    a_pos, b_pos, (y_p, _) = fixed_sites(grid_size)
    if task == "xor":
        H = grid_size if isinstance(grid_size, int) else int(grid_size[0])
        return [a_pos, b_pos, ((2 * y_p - b_pos[0]) % H, b_pos[1])]
    return [a_pos, b_pos]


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
    c: Optional[Tuple[int, int]] = None,
) -> bool:
    """Whether a transistor can be built for this layout within the run window.

    - Ports must not overlap: every pair at least min_sep cells apart (Chebyshev).
    - Causality: the slowest design that always works routes A's wire past B and on to P,
      so B's influence can cut it right where it starts. That needs the A -> B -> P trip
      (grid distance, 1 cell per tick) to fit in the run window with `slack` ticks to spare
      for the gate to act and for P to read the arrival.
    Layouts failing either test can never be solved by any field, so they are dropped.
    With a second control c (xor), c must also be clear of every other site and the A -> c -> port
    trips must fit the window too.
    """
    if isinstance(grid_size, int):
        H = W = int(grid_size)
    else:
        H, W = int(grid_size[0]), int(grid_size[1])

    def cheb(u, v) -> int:
        dy = abs(u[0] - v[0]) % H
        dx = abs(u[1] - v[1]) % W
        return max(min(dy, H - dy), min(dx, W - dx))

    controls = [b] if c is None else [b, c]
    if min(cheb(a, b), cheb(a, p), cheb(b, p)) < min_sep:
        return False
    if c is not None and min(cheb(c, a), cheb(c, b), cheb(c, p)) < min_sep:
        return False
    budget = int(route_steps) - int(slack)
    if any(torus_manhattan(a, x, H, W) + torus_manhattan(x, p, H, W) > budget for x in controls):
        return False
    if sink is None:
        return True
    # The sink must be distinguishable from P, clear of A and the controls, and reachable via each
    # control in time (a control diverts A's signal to S, so the A -> control -> S trip must fit too).
    if cheb(sink, p) < sink_sep or min(cheb(sink, x) for x in [a] + controls) < min_sep:
        return False
    return all(torus_manhattan(a, x, H, W) + torus_manhattan(x, sink, H, W) <= budget for x in controls)


def sample_layouts(
    n: int,
    grid_size: int | Tuple[int, int] = 64,
    *,
    generator: Optional[torch.Generator] = None,
    route_steps: int = 96,
    task: str = TASK,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fully random switch layouts: the inputs, P and S uniform over the grid, keeping only those that
    pass layout_solvable (no overlapping ports; S distinguishable from P; A -> control -> P and
    A -> control -> S fit the run window for every control).

    Returns positions (n, n_inputs, 2) = (A, B[, C]) and port_positions (n, 2, 2) = (P, S).
    """
    xor = task == "xor"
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
        ys = torch.randint(0, H, (5 if xor else 4,), generator=gen).tolist()
        xs = torch.randint(0, W, (5 if xor else 4,), generator=gen).tolist()
        A, Bp, P, S = (ys[0], xs[0]), (ys[1], xs[1]), (ys[2], xs[2]), (ys[3], xs[3])
        Cp = (ys[4], xs[4]) if xor else None
        if not layout_solvable(A, Bp, P, (H, W), route_steps, sink=S, c=Cp):
            continue
        pos_out.append([A, Bp] + ([Cp] if xor else []))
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


# Input bit pairs (A, B). "all" = full truth table; "active" = A fires (pass 10 + divert 11).
CASE_SETS: Dict[str, Tuple[Tuple[float, float], ...]] = {
    "all": ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)),
    "active": ((1.0, 0.0), (1.0, 1.0)),
}
# Input bit triples (A, B, C) for xor. "active" = A fires, every (B, C).
XOR_CASE_SETS: Dict[str, Tuple[Tuple[float, float, float], ...]] = {
    "all": tuple((a, b, c) for a in (0.0, 1.0) for b in (0.0, 1.0) for c in (0.0, 1.0)),
    "active": ((1.0, 0.0, 0.0), (1.0, 0.0, 1.0), (1.0, 1.0, 0.0), (1.0, 1.0, 1.0)),
}


def case_set(task: str, cases: str) -> Tuple[Tuple[float, ...], ...]:
    sets = XOR_CASE_SETS if task == "xor" else CASE_SETS
    if cases not in sets:
        raise ValueError(f"cases must be one of {sorted(sets)}, got {cases!r}")
    return sets[cases]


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
    task: str = TASK,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample switch episodes; targets (B, 2) = (P: A and not divert, S: A and divert), where divert
    is B (transistor) or B XOR C (xor). positions is (B, n_inputs, 2).

    port_positions is (B, 2, 2) = (P, S).

    cases="all": balanced (00, 10, 01, 11). cases="active": only (10, 11) — A fires, so every
    episode needs pass-vs-divert. Training and held-out both use "active".

    layout="random" (default): batch_size // n_cases random layouts, each run on every case in
    the set (batch_size must be a multiple of n_cases).
    layout="jitter": same around fixed_sites.
    layout="fixed": every episode uses fixed_sites, cases in set order.
    """
    case_bits = torch.tensor(case_set(task, cases), dtype=torch.float32)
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
        lay_pos, lay_port = sample_layouts(n_layouts, grid_size, generator=gen, route_steps=route_steps, task=task)
        bits = case_bits.repeat(n_layouts, 1)
        positions = lay_pos.repeat_interleave(n_cases, dim=0)
        port_positions = lay_port.repeat_interleave(n_cases, dim=0)
    elif layout == "jitter":
        if task != TASK:
            raise ValueError("jittered layouts are only implemented for the transistor")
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
        _, _, p_pos = fixed_sites(grid_size)
        positions = torch.tensor([fixed_inputs(grid_size, task)], dtype=torch.long).repeat(int(batch_size), 1, 1)
        port_positions = torch.tensor([[p_pos, fixed_sink(grid_size)]], dtype=torch.long).repeat(int(batch_size), 1, 1)
    else:
        raise ValueError(f"layout must be 'fixed', 'jitter', or 'random', got {layout!r}")
    targets = task_targets(task, bits)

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
    logits = out["logits"]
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
    task = getattr(model, "task", TASK)
    n_cases = len(case_set(task, cases))

    bits_all, targets_all, pos_all, port_all = sample_routing_batch(
        n, grid_size, seed=seed, device=device, layout=layout,
        route_steps=model.route_steps, jitter=jitter, cases=cases, task=task,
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
    per_case = {}
    if task == "xor":  # qx<B><C>: episodes right with A on and that (B, C)
        c_on = bits_all[:, 2] > 0.5
        for bb in (0, 1):
            for cc in (0, 1):
                per_case[f"qx{bb}{cc}"] = _q(a_on & (b_on == bool(bb)) & (c_on == bool(cc)))
    return {
        **per_case,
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
    if spec.get("arch") != ARCH:
        raise ValueError(
            f"checkpoint architecture {spec.get('arch', 'pre-v3')!r} is not {ARCH!r}; "
            "it cannot be loaded into the config-learned shared-channel Grossberg transistor"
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
        shunt_k=spec.get("shunt_k", 0.0),
        shunt_radius=spec.get("shunt_radius", 3),
        shunt_sigma=spec.get("shunt_sigma", 1.5),
        shunt_exclude_radius=spec.get("shunt_exclude_radius", 1),
        center_k=spec.get("center_k", 0.0),
        shunt_signal=spec.get("shunt_signal", "identity"),
        grossberg_dt=spec.get("grossberg_dt", 1.0),
        task=spec.get("task", TASK),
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
    curriculum_jitter_frac: float = 0.0,
    curriculum_jitter_max: int = 12,
    default_g: float = 0.65,
    a_init_g: float = 0.40,
    fn_weight: float = 2.0,
    coverage_cost: float = 0.0,
    g_cost: float = 0.0,
    g_cost_gamma: float = 0.5,
    shunt_k: float = 0.0,
    shunt_radius: int = 3,
    shunt_sigma: float = 1.5,
    shunt_exclude_radius: int = 1,
    center_k: float = 0.0,
    shunt_signal: str = "identity",
    grossberg_dt: float = 1.0,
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
    task: str = TASK,
    fresh_optimizer: bool = False,
) -> Optional[str]:
    """Train the wave switch (P fires iff A and not divert; divert = B, or B XOR C for task="xor")
    with class-balanced BCE.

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
    n_train_cases = len(case_set(task, train_cases))
    if task != TASK and layout == "jitter":
        raise ValueError("jittered layouts are only implemented for the transistor")
    rule = "P = A and not (B xor C), S = A and (B xor C)" if task == "xor" else "P = A and not B, S = A and B"
    case_names = ", ".join("".join(str(int(v)) for v in c[1:]) for c in case_set(task, train_cases))

    def case_log(m: Dict[str, float]) -> str:
        if task == "xor":
            return "BC: " + " ".join(f"{k[2:]}={m[k]:.2f}" for k in ("qx00", "qx01", "qx10", "qx11"))
        return f"10={m['q10']:.2f} 11={m['q11']:.2f}"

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
        shunt_k=float(shunt_k),
        shunt_radius=int(shunt_radius),
        shunt_sigma=float(shunt_sigma),
        shunt_exclude_radius=int(shunt_exclude_radius),
        center_k=float(center_k),
        shunt_signal=str(shunt_signal),
        grossberg_dt=float(grossberg_dt),
        task=task,
    ).to(device)
    seed_optimizer = None
    if seed_path and os.path.isfile(seed_path):
        try:
            blob = torch.load(seed_path, map_location=device, weights_only=False)
            if isinstance(blob, dict) and blob.get("_waveguide_router"):
                loaded = routing_model_from_blob(blob, device=device)
                model.load_state_dict(loaded.state_dict(), strict=True)
                if not fresh_optimizer:
                    seed_optimizer = blob.get("optimizer")
                print(
                    f"Warm-starting WaveguideRouter from {seed_path}"
                    + (" (fresh Adam)" if fresh_optimizer else "")
                )
        except Exception as e:
            print(f"Skipping warm-start from {seed_path}: {e}")

    def _apply_ocos(m: WaveguideRouter) -> None:
        # Training-run OCOS hyperparameters win over whatever a warm-start seed stored.
        m.shunt_k = float(shunt_k)
        m.shunt_radius = int(shunt_radius)
        m.shunt_sigma = float(shunt_sigma)
        m.shunt_exclude_radius = int(shunt_exclude_radius)
        m.center_k = float(center_k)
        m.shunt_signal = str(shunt_signal)
        m.grossberg_dt = float(grossberg_dt)
        m.media.set_shunt(
            shunt_k=m.shunt_k,
            center_k=m.center_k,
            shunt_radius=m.shunt_radius,
            shunt_sigma=m.shunt_sigma,
            shunt_exclude_radius=m.shunt_exclude_radius,
            signal=m.shunt_signal,
            dt=m.grossberg_dt,
        )

    model.train()
    model.g_cost_gamma = float(g_cost_gamma) if g_cost > 0 else None
    model.media.surrogate_beta = surrogate_beta
    model.media.surrogate_height = float(surrogate_height)
    _apply_ocos(model)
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
        f"Wave {'XOR switch' if task == 'xor' else 'transistor'} {run_id}: "
        f"config Grossberg shared-channel ({ARCH}) layout={layout} grid={grid_size}x{grid_size} "
        f"hidden={hidden_dim} warmup={warmup_steps} route={route_steps} steps={steps} batch={train_batch_size} "
        f"lr={lr:g} (warmup {lr_warmup_steps} steps, optimizer {'restored' if seed_optimizer is not None else 'fresh'}) sharpness={model.final_sharpness:g} "
        f"gradients={'surrogate beta=%g height=%g' % (surrogate_beta, surrogate_height) if surrogate_beta is not None else 'exact'} "
        f"loss=class-balanced BCE fn_weight={float(fn_weight):g} train_cases={train_cases}({n_train_cases}) "
        f"device={device}"
        + (
            f" curriculum=fixed:{curriculum_fixed_frac:.0%}->random"
            if use_curriculum else ""
        )
        + f" default_g={model.default_g:g} a_init_g={model.a_init_g:g}"
        + (
            f" OCOS(shunt_k={float(shunt_k):g} R={int(shunt_radius)} σ={float(shunt_sigma):g}"
            f" excl={int(shunt_exclude_radius)} center_k={float(center_k):g} f={shunt_signal})"
            if float(shunt_k) > 0 or float(center_k) > 0
            else ""
        )
        + (
            f" coverage_cost={float(coverage_cost):g}*mean(coverage)"
            if float(coverage_cost) > 0
            else ""
        )
        + (
            f" g_cost={float(g_cost):g}*mean((g/g_max)^{float(g_cost_gamma):g})"
            if float(g_cost) > 0
            else ""
        )
    )
    heldout_desc = (
        f"{heldout_n // n_train_cases} fully random solvable layouts x {n_train_cases} active cases "
        f"({'B,C = ' if task == 'xor' else 'B = '}{case_names})"
        if eval_layout == "random"
        else (
            f"fixed layout, each active case once"
            if eval_layout == "fixed"
            else f"jitter r={jitter}, {heldout_n // n_train_cases} layouts x {n_train_cases} active cases"
        )
    )
    print(
        f"Held-out switch test (P and S read A's channel; {rule}): {heldout_n} episodes, "
        f"{heldout_desc}. Train starts at stage={stage0}. "
        f"Start cases={start['acc']:.3f} (cases with every output right) balanced={start['bal_acc']:.3f} (per output) "
        f"({case_log(start)})."
    )
    status({
        "run": run_id,
        "status": "running",
        "gen": 0,
        "total": steps,
        "kind": "route",
        "logic": task,
        "layout": layout,
        "notes": f"route {run_id} {task.upper()} ({grid_size}x{grid_size} {layout} stage={stage0})",
    })

    best_key = (-1.0, -1.0, float("-inf"))
    best_cases = 0.0  # fraction of cases fully right at the best checkpoint (what the viewer shows)
    best_path: Optional[str] = None
    t0 = time.time()
    os.makedirs(save_dir, exist_ok=True)
    last_stage_label = stage0

    try:
        for step in range(1, int(steps) + 1):
            if use_curriculum:
                train_layout, train_jitter, stage_label = curriculum_layout_at(
                    step, steps, fixed_frac=curriculum_fixed_frac,
                )
                step_batch = n_train_cases if train_layout == "fixed" else train_batch_size
            else:
                train_layout, train_jitter, stage_label = layout, int(jitter), layout
                step_batch = train_batch_size
            if stage_label != last_stage_label:
                print(f"Curriculum stage -> {stage_label} (step {step}/{steps})")
                last_stage_label = stage_label

            bits, targets, positions, port_positions = sample_routing_batch(
                step_batch, grid_size, device=device, layout=train_layout,
                route_steps=route_steps, jitter=train_jitter, cases=train_cases, task=task,
            )
            out = model(bits, positions, port_positions=port_positions, grid_size=grid_size)
            loss, bce_t = routing_loss(out, targets, fn_weight=float(fn_weight))
            cov_t = out["coverage"].mean() if float(coverage_cost) > 0 else None
            if cov_t is not None:
                loss = loss + float(coverage_cost) * cov_t
            cost_t = out["g_cost"].mean() if out.get("g_cost") is not None else None
            if cost_t is not None:
                loss = loss + float(g_cost) * cost_t
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step, float(lr), lr_warmup_steps)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            should_eval = (step == 1) or (step % max(1, int(eval_every)) == 0) or (step == steps)
            if should_eval:
                train_bal = balanced_accuracy(out["active"], targets)
                m = evaluate_routing(
                    model, n=heldout_n, grid_size=grid_size, layout=eval_layout,
                    jitter=jitter if eval_layout == "jitter" else 4, cases=train_cases,
                )
                score, bal, cov = m["acc"], m["bal_acc"], m["coverage"]
                print(
                    f"Step {step}/{steps} (ep {step * int(step_batch)})  stage={stage_label}  "
                    f"loss={loss.item():.3f}  train_bal={train_bal:.3f}  "
                    + (f"covcost={float(cov_t):.3f}  " if cov_t is not None else "")
                    + (f"gcost={float(cost_t):.3f}  " if cost_t is not None else "")
                    + f"| held-out[{eval_layout}]: "
                    f"cases={score:.3f} bal={bal:.3f} "
                    f"P={m['p_acc']:.2f} S={m['s_acc']:.2f} layouts={m['layouts_solved']:.2f} cov={cov:.3f} lat={m['latency']:.1f} "
                    f"peak on>={m['peak_on_min']:.3f} off<={m['peak_off_max']:.3f}  "
                    f"({case_log(m)})  "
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
                    # (xor: q10, q11 replaced by qx00, qx01, qx10, qx11 for B, C)
                    "hist_row": [
                        step, score, m["bce"], cov, score, score,
                        *((m["qx00"], m["qx01"], m["qx10"], m["qx11"]) if task == "xor" else (m["q10"], m["q11"])),
                        train_loss,
                    ],
                    "notes": (
                        f"route {run_id} {task.upper()} bal={bal:.2f} layouts={m['layouts_solved']:.2f} "
                        f"stage={stage_label} default_g={model.default_g:.3f} a_init_g={model.a_init_g:.3f}"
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
