"""Single-channel OR waveguide routing to a localized port P via P-beacon waves.

Physics (100% coordinate-free, local, periodic 2D torus):
  1. Warmup phase (warmup_steps, default 64 on 64x64):
     Port P fires a one-tick beacon pulse onto a fixed isotropic excitable
     channel u_p (g=0.65, theta=0.50). As P's beacon ring sweeps across the
     entire torus, each cell remodels its hidden state h ONLY while the beacon
     wavefront is active in its local 3x3 neighborhood (wavefront-gated
     plasticity). That prevents uniform drift over idle ticks and leaves a
     bounded, scale-invariant direction-to-P guide field latched in h.
  2. Routing phase (route_steps, default 64):
     PropagationFieldGenerator maps the latched h ONCE into directional
     conductances g(L, R, U, D) and thresholds theta. A and/or B then inject
     one-tick pulses onto a single shared excitable channel u steered straight
     to P by (g, theta) while suppressing wave spread elsewhere.
"""

from __future__ import annotations

import hashlib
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
    PropagationFieldGenerator,
    crop_port,
)

HELDOUT_SEED = 20261204
HELDOUT_N = 32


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


class WaveguideRouter(nn.Module):
    """Coordinate-free CA that latches P's beacon wave and sculpts (g, theta) to steer pulses to P."""

    def __init__(
        self,
        *,
        hidden_dim: int = 16,
        mlp_dim: int = 64,
        warmup_steps: int = 64,
        route_steps: int = 64,
        pulse_radius: int = 1,
        g_max: float = 0.78,
        theta_min: float = 0.35,
        theta_max: float = 0.90,
        default_g: float = 0.65,
        default_theta: float = 0.50,
        event_threshold: float = 0.5,
        use_checkpoint: bool = True,
    ):
        super().__init__()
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
        self.use_checkpoint = bool(use_checkpoint)

        self.media = ExcitableMediaSimulator()
        # HiddenCA observes [h, u_beacon] during the P-beacon warmup sweep.
        self.hidden_ca = HiddenCA(
            n_in=1,
            hidden_dim=self.hidden_dim,
            mlp_dim=self.mlp_dim,
            residual_scale=0.5,
        )
        # Small nonzero output init gives perception/mlp1 immediate gradient on step 1
        # while keeping initial h tiny (|h|~0.05) so g/theta start near safe defaults.
        with torch.no_grad():
            self.hidden_ca.mlp2.weight.normal_(0.0, 0.05)
        # Single shared excitable wave channel modulated by learned directional g and theta.
        self.prop_gen = PropagationFieldGenerator(
            hidden_dim=self.hidden_dim,
            n_in=1,
            learn_directional=True,
            learn_threshold=True,
            learn_refractory=False,
            default_g=self.default_g,
            g_max=self.g_max,
            default_theta=self.default_theta,
            theta_min=self.theta_min,
            theta_max=self.theta_max,
        )
        # Wider head weights give HiddenCA immediate gradient; frozen biases keep
        # resting h=0 at the safe default medium and prevent global shutdown cheats.
        with torch.no_grad():
            self.prop_gen.g_head.weight.normal_(0.0, 0.5)
            self.prop_gen.theta_head.weight.normal_(0.0, 0.5)
        self.prop_gen.g_head.bias.requires_grad_(False)
        self.prop_gen.theta_head.bias.requires_grad_(False)

        self.decoder = OutputDecoder(
            eval_start_frac=0.0,
            event_threshold=self.event_threshold,
        )
        self.eval_start_frac = 0.0
        self.unroll_steps = self.route_steps
        self._weights_loaded = False

    def spec(self) -> Dict[str, object]:
        return {
            "task": "waveguide_or_beacon_v2",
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
        }

    def _beacon_step(
        self,
        h: torch.Tensor,
        u_p: torch.Tensor,
        r_p: torch.Tensor,
        pulse_p: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, _, H, W = u_p.shape
        g_iso = u_p.new_full((B, 1, 4, H, W), self.default_g)
        th_iso = u_p.new_full((B, 1, H, W), self.default_theta)
        u_p_next, r_p_next = self.media.step_input(u_p, r_p, g_iso, th_iso, pulse=pulse_p)
        # Local wavefront-gated plasticity: cells update h ONLY while P's beacon wave is
        # present in their local 3x3 neighborhood, then latch cleanly without idle drift.
        u_local = F.max_pool2d(F.pad(u_p_next, (1, 1, 1, 1), mode="circular"), kernel_size=3, stride=1)
        h_proposed = self.hidden_ca(h, u_p_next, stochastic_mask=False)
        h_next = h + u_local * (h_proposed - h)
        return h_next, u_p_next, r_p_next

    def _route_step(
        self,
        u: torch.Tensor,
        r: torch.Tensor,
        g: torch.Tensor,
        theta: torch.Tensor,
        pulse: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.media.step_input(u, r, g, theta, pulse=pulse)

    def _encode_port_pulse(
        self,
        port_positions: torch.Tensor,
        grid_size: int | Tuple[int, int],
        device: torch.device,
    ) -> torch.Tensor:
        pos = port_positions.to(device=device, dtype=torch.long)
        if pos.dim() == 2:
            pos = pos.unsqueeze(1)
        B = pos.shape[0]
        ones = torch.ones((B, 1), device=device, dtype=torch.float32)
        return InputEncoder(self.pulse_radius).encode_batch(ones, pos, grid_size).to(device)

    @torch.no_grad()
    def init_state(
        self,
        batch_size: int,
        grid_size: int | Tuple[int, int],
        device: Optional[torch.device] = None,
        port_positions: Optional[torch.Tensor] = None,
        dtype: torch.dtype = torch.float32,
    ) -> Dict[str, torch.Tensor]:
        """Episode state after P's beacon wave has swept the torus and sculpted (g, theta)."""
        if isinstance(grid_size, int):
            H = W = int(grid_size)
        else:
            H, W = int(grid_size[0]), int(grid_size[1])
        if device is None:
            device = next(self.parameters()).device
        if port_positions is None:
            port_positions = torch.tensor([[H // 2, W // 2]] * int(batch_size), dtype=torch.long)
        port_positions = port_positions.to(device=device, dtype=torch.long)
        if port_positions.dim() == 3:
            port_positions = port_positions[:, 0, :]

        pulse_p0 = self._encode_port_pulse(port_positions, (H, W), device=device).to(dtype=dtype)
        no_pulse = torch.zeros_like(pulse_p0)
        zero_u = torch.zeros((int(batch_size), 1, H, W), device=device, dtype=dtype)
        u_p = zero_u.clone()
        r_p = zero_u.clone()
        h = torch.zeros((int(batch_size), self.hidden_dim, H, W), device=device, dtype=dtype)

        for t in range(self.warmup_steps):
            h, u_p, r_p = self._beacon_step(h, u_p, r_p, pulse_p0 if t == 0 else no_pulse)

        g, theta, _ = self.prop_gen(h)
        u = zero_u.clone()
        r = zero_u.clone()
        return {
            "u": u,
            "r": r,
            "h": h,
            "g": g,
            "theta": theta,
        }

    def step_state(
        self,
        state: Dict[str, torch.Tensor],
        pulse: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Advance the shared wave channel by one tick through the frozen guide field (g, theta)."""
        u = state["u"]
        if pulse is None:
            pulse = torch.zeros_like(u)
        u_next, r_next = self._route_step(u, state["r"], state["g"], state["theta"], pulse)
        return {
            "u": u_next,
            "r": r_next,
            "h": state["h"],
            "g": state["g"],
            "theta": state["theta"],
        }

    def encode_shared_pulse(
        self,
        bits: torch.Tensor,
        positions: torch.Tensor,
        grid_size: int | Tuple[int, int],
        device: torch.device,
    ) -> torch.Tensor:
        """Encode A and B onto a single shared channel u (B, 1, H, W)."""
        enc = InputEncoder(self.pulse_radius).encode_batch(bits, positions, grid_size).to(device)
        return enc.amax(dim=1, keepdim=True)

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
            port_positions = torch.tensor([p_pos], dtype=torch.long).repeat(B, 1)
        port_positions = port_positions.to(device=device, dtype=torch.long)
        if port_positions.dim() == 3:
            port_positions = port_positions[:, 0, :]

        Tw = self.warmup_steps if warmup_steps is None else int(warmup_steps)
        Tr = self.route_steps if route_steps is None else int(route_steps)

        pulse_p0 = self._encode_port_pulse(port_positions, (H, W), device=device)
        pulse0 = self.encode_shared_pulse(bits, positions, (H, W), device=device)
        no_pulse = torch.zeros_like(pulse0)

        h = torch.zeros((B, self.hidden_dim, H, W), device=device)
        u_p = torch.zeros((B, 1, H, W), device=device)
        r_p = torch.zeros((B, 1, H, W), device=device)
        u = torch.zeros((B, 1, H, W), device=device)
        r = torch.zeros((B, 1, H, W), device=device)

        do_ckpt = self.use_checkpoint and torch.is_grad_enabled() and not record_fields

        # Phase 1: P emits an isotropic beacon wave that sweeps the torus; cells latch h locally.
        for t in range(Tw):
            pp = pulse_p0 if t == 0 else no_pulse
            if do_ckpt:
                h, u_p, r_p = checkpoint(
                    self._beacon_step, h, u_p, r_p, pp, use_reentrant=False
                )
            else:
                h, u_p, r_p = self._beacon_step(h, u_p, r_p, pp)

        # Compute the static spatial guide field (g, theta) once from the latched warmup h.
        g, theta, _ = self.prop_gen(h)

        u_steps: List[torch.Tensor] = []
        # Phase 2: A/B pulse is steered by (g, theta) across Tr ticks.
        for t in range(Tr):
            pulse = pulse0 if t == 0 else no_pulse
            if do_ckpt:
                u, r = checkpoint(self._route_step, u, r, g, theta, pulse, use_reentrant=False)
            else:
                u, r = self._route_step(u, r, g, theta, pulse)
            u_steps.append(u)

        u_trace = torch.stack(u_steps, dim=1)  # (B, Tr, 1, H, W)
        decoded = self.decoder.decode(crop_port(u_trace, port_positions), eval_start=0)

        cell_peak = u_trace.amax(dim=1)  # (B, 1, H, W)
        coverage = cell_peak.mean(dim=(-3, -2, -1))  # (B,)
        mean_u = u_trace.mean(dim=(1, 2, 3, 4))  # (B,)

        result: Dict[str, object] = {
            **decoded,
            "u_trace": u_trace,
            "coverage": coverage,
            "mean_u": mean_u,
            "port_positions": port_positions,
            "g": g,
            "theta": theta,
            "final_state": {"h": h, "u": u, "r": r, "g": g, "theta": theta},
        }
        if record_fields:
            result["history"] = {
                "h": h.detach().unsqueeze(1),
                "g": g.detach().unsqueeze(1),
                "theta": theta.detach().unsqueeze(1),
            }
        return result


def fixed_sites(
    grid_size: int | Tuple[int, int],
) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    """Fixed geometry: A and B on the left, P on the right halfway between them.

    Returns ((y_a, x_a), (y_b, x_b), (y_p, x_p)).
    On a 64x64 grid this is A=(16, 8), B=(48, 8), P=(32, 56).
    """
    if isinstance(grid_size, int):
        H = W = int(grid_size)
    else:
        H, W = int(grid_size[0]), int(grid_size[1])
    x_left = max(1, W // 8)
    x_right = min(W - 2, (7 * W) // 8)
    y_a = max(1, H // 4)
    y_b = min(H - 2, (3 * H) // 4)
    if y_b <= y_a:
        y_a, y_b = 1, max(2, H - 2)
    y_p = (y_a + y_b) // 2
    return (y_a, x_left), (y_b, x_left), (y_p, x_right)


def sample_routing_batch(
    batch_size: int,
    grid_size: int | Tuple[int, int] = 64,
    *,
    seed: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample balanced (00, 10, 01, 11) OR episodes at the fixed A, B, P sites."""
    gen = torch.Generator()
    if seed is not None:
        gen.manual_seed(int(seed))
    else:
        gen.seed()

    quads = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float32)
    reps = (int(batch_size) + 3) // 4
    bits = quads.repeat(reps, 1)[:batch_size]
    perm = torch.randperm(batch_size, generator=gen)
    bits = bits[perm]
    targets = ((bits[:, 0] + bits[:, 1]) > 0.5).to(torch.float32).unsqueeze(1)
    a_pos, b_pos, p_pos = fixed_sites(grid_size)
    positions = torch.tensor([a_pos, b_pos], dtype=torch.long).view(1, 2, 2).repeat(int(batch_size), 1, 1)
    port_positions = torch.tensor([p_pos], dtype=torch.long).repeat(int(batch_size), 1)

    if device is not None:
        bits = bits.to(device)
        targets = targets.to(device)
        positions = positions.to(device)
        port_positions = port_positions.to(device)
    return bits, targets, positions, port_positions


def routing_loss(
    out: Dict[str, object],
    targets: torch.Tensor,
    *,
    spread_weight: float = 0.3,
    coverage_target: float = 0.15,
    energy_weight: float = 0.8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Arrival BCE at P plus accuracy-and-arrival-gated spread/energy penalties.

    - Per-sample arrival gate sigmoid(logits.detach()): missed pulses get ~0 spread
      penalty so a dying pulse is never pushed down further.
    - Batch-accuracy gate: ramps from 0 at batch_acc<=0.85 to 1 at batch_acc=1.0,
      so if accuracy ever dips (e.g. a beam pinches off), the spread penalty pauses
      immediately and BCE recovers 100% arrival before tightening resumes.
    """
    logits = out["logits"]
    tgt = targets.to(logits.device, logits.dtype)
    bce_per = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none").squeeze(1)
    bce = bce_per.mean()

    coverage = out["coverage"]
    mean_u = out["mean_u"]
    with torch.no_grad():
        batch_acc = ((logits > 0.0).to(tgt.dtype) == tgt).to(logits.dtype).mean()
        acc_gate = ((batch_acc - 0.85) / 0.15).clamp(0.0, 1.0)
        arrival_gate = acc_gate * torch.sigmoid(logits.squeeze(1)) * tgt.squeeze(1)
    spread_per = float(spread_weight) * F.relu(coverage - float(coverage_target)) + float(energy_weight) * mean_u
    spread_loss = (arrival_gate * spread_per).mean()

    total = bce + spread_loss
    return total, bce, coverage.mean()


@torch.no_grad()
def evaluate_routing(
    model: WaveguideRouter,
    *,
    n: int = HELDOUT_N,
    grid_size: int | Tuple[int, int] = 64,
    seed: int = HELDOUT_SEED,
    batch_size: int = 16,
    spread_weight: float = 0.3,
    coverage_target: float = 0.15,
    energy_weight: float = 0.8,
) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device

    bits_all, targets_all, pos_all, port_all = sample_routing_batch(
        n, grid_size, seed=seed, device=device
    )
    ok_list = []
    bce_sum = 0.0
    cov_pos_list = []
    latencies = []
    n_total = bits_all.shape[0]

    for start in range(0, n_total, max(1, int(batch_size))):
        end = min(n_total, start + max(1, int(batch_size)))
        b = bits_all[start:end]
        tgt = targets_all[start:end]
        pos = pos_all[start:end]
        port = port_all[start:end]
        out = model(b, pos, port_positions=port, grid_size=grid_size)
        _, bce, _ = routing_loss(
            out, tgt,
            spread_weight=spread_weight,
            coverage_target=coverage_target,
            energy_weight=energy_weight,
        )
        bce_sum += float(bce.item()) * (end - start)
        active = out["active"]
        ok_list.append((active == tgt).to(torch.float32).squeeze(1))
        pos_mask = tgt.squeeze(1) > 0.5
        if pos_mask.any():
            cov_pos_list.append(out["coverage"][pos_mask])
        lat = out["latency"].squeeze(1)
        lat_mask = pos_mask & (lat >= 0)
        if lat_mask.any():
            latencies.append(lat[lat_mask].to(torch.float32))

    ok = torch.cat(ok_list, dim=0)
    a_on = bits_all[:, 0] > 0.5
    b_on = bits_all[:, 1] > 0.5

    def _q(mask: torch.Tensor) -> float:
        return float(ok[mask].mean().item()) if mask.any() else 0.0

    cov_pos = float(torch.cat(cov_pos_list).mean().item()) if cov_pos_list else 0.0
    mean_lat = float(torch.cat(latencies).mean().item()) if latencies else 0.0
    model.train(was_training)
    return {
        "acc": float(ok.mean().item()),
        "q00": _q((~a_on) & (~b_on)),
        "q10": _q(a_on & (~b_on)),
        "q01": _q((~a_on) & b_on),
        "q11": _q(a_on & b_on),
        "bce": bce_sum / max(1, n_total),
        "coverage": cov_pos,
        "latency": mean_lat,
    }
