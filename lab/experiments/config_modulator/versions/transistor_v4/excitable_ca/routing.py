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

# Target at P as a function of (A, B) bits: the wave transistor. A is the signal, B the gate;
# P fires iff A fires and B does not.
LOGIC_TARGETS: Dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
    "transistor": lambda a, b: ((a > 0.5) & (b < 0.5)).to(torch.float32),
}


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


ARCH = "config_modulator_v4"
TASK = "transistor"


class WaveguideRouter(nn.Module):
    """Wave transistor on a learned excitable medium: a configuration CA lays down the wires,
    a modulator CA lets one wave close another wave's wire.

    Episode (local, periodic 2D torus):
      1. Warmup / configuration (warmup_steps): P fires a one-tick beacon on a fixed
         isotropic channel. config_ca updates h only where the beacon wavefront is locally
         present (it latches, no idle drift). prop_gen then maps h ONCE to the static
         directional conductances g_dir (L, R, U, D) and thresholds theta: the wires.
      2. Routing / run (route_steps): A (signal) and/or B (gate) fire one-tick pulses onto a
         shared route channel u. Every tick, in every cell, mod_ca updates a modulator state
         m from [m, u, h] and a per-cell gate s = 1 - sigmoid(w . m + b) in (0, 1) scales all
         four conductances: g = s * g_dir. s can only close a wire (s <= 1) and cannot change
         its direction (all four scale together).

    Task: P fires iff A AND NOT B (B gates A off).

    The gate bias b is frozen at mod_gate_bias (s ~ 0.98 at m = 0) so the modulator cannot
    close every wire at once through one shared parameter; closing must come from m.
    """

    def __init__(
        self,
        *,
        hidden_dim: int = 16,
        mlp_dim: int = 64,
        mod_dim: int = 8,
        warmup_steps: int = 64,
        route_steps: int = 64,
        pulse_radius: int = 1,
        g_max: float = 0.78,
        theta_min: float = 0.35,
        theta_max: float = 0.90,
        default_g: float = 0.65,
        default_theta: float = 0.50,
        event_threshold: float = 0.5,
        mod_residual_scale: float = 0.1,
        mod_gate_bias: float = -4.0,
        use_checkpoint: bool = True,
    ):
        super().__init__()
        self.logic = TASK
        self.hidden_dim = int(hidden_dim)
        self.mlp_dim = int(mlp_dim)
        self.mod_dim = int(mod_dim)
        self.warmup_steps = int(warmup_steps)
        self.route_steps = int(route_steps)
        self.pulse_radius = int(pulse_radius)
        self.g_max = float(g_max)
        self.theta_min = float(theta_min)
        self.theta_max = float(theta_max)
        self.default_g = float(default_g)
        self.default_theta = float(default_theta)
        self.event_threshold = float(event_threshold)
        self.mod_residual_scale = float(mod_residual_scale)
        self.mod_gate_bias = float(mod_gate_bias)
        self.use_checkpoint = bool(use_checkpoint)

        self.media = ExcitableMediaSimulator()

        # Network 1: configuration CA, observes [h, u_beacon] during warmup.
        self.config_ca = HiddenCA(n_in=1, hidden_dim=self.hidden_dim, mlp_dim=self.mlp_dim, residual_scale=0.5)
        with torch.no_grad():
            self.config_ca.mlp2.weight.normal_(0.0, 0.05)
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
        # Small head weights + frozen biases: the field starts at the default medium and
        # changes gradually (the setting that trained OR routing to ~0.1 coverage).
        with torch.no_grad():
            self.prop_gen.g_head.weight.normal_(0.0, 0.05)
            self.prop_gen.theta_head.weight.normal_(0.0, 0.05)
        self.prop_gen.g_head.bias.requires_grad_(False)
        self.prop_gen.theta_head.bias.requires_grad_(False)

        # Network 2: modulator CA, observes [m, u_route, h] every routing tick (h = context).
        self.mod_ca = HiddenCA(
            n_in=1 + self.hidden_dim, hidden_dim=self.mod_dim, mlp_dim=self.mlp_dim,
            residual_scale=self.mod_residual_scale,
        )
        with torch.no_grad():
            self.mod_ca.mlp2.weight.normal_(0.0, 0.05)
        self.gate_head = nn.Conv2d(self.mod_dim, 1, kernel_size=1)
        with torch.no_grad():
            self.gate_head.weight.normal_(0.0, 1.0)
            self.gate_head.bias.fill_(self.mod_gate_bias)
        self.gate_head.bias.requires_grad_(False)

        self.decoder = OutputDecoder(eval_start_frac=0.0, event_threshold=self.event_threshold)
        self.eval_start_frac = 0.0
        self.unroll_steps = self.route_steps
        self._weights_loaded = False

    def spec(self) -> Dict[str, object]:
        return {
            "task": TASK,
            "arch": ARCH,
            "hidden_dim": self.hidden_dim,
            "mlp_dim": self.mlp_dim,
            "mod_dim": self.mod_dim,
            "warmup_steps": self.warmup_steps,
            "route_steps": self.route_steps,
            "pulse_radius": self.pulse_radius,
            "g_max": self.g_max,
            "theta_min": self.theta_min,
            "theta_max": self.theta_max,
            "default_g": self.default_g,
            "default_theta": self.default_theta,
            "event_threshold": self.event_threshold,
            "mod_residual_scale": self.mod_residual_scale,
            "mod_gate_bias": self.mod_gate_bias,
        }

    def gate(self, m: torch.Tensor) -> torch.Tensor:
        """Per-cell conductance scale s in (0, 1): 1 = wire open, 0 = closed. (B, 1, H, W)."""
        return 1.0 - torch.sigmoid(self.gate_head(m))

    def _beacon_step(self, h, u_p, r_p, pulse_p):
        B, _, H, W = u_p.shape
        g_iso = u_p.new_full((B, 1, 4, H, W), self.default_g)
        th_iso = u_p.new_full((B, 1, H, W), self.default_theta)
        u_p_next, r_p_next = self.media.step_input(u_p, r_p, g_iso, th_iso, pulse=pulse_p)
        # Wavefront-gated configuration: h changes only while the beacon passes, then latches.
        u_local = F.max_pool2d(F.pad(u_p_next, (1, 1, 1, 1), mode="circular"), kernel_size=3, stride=1)
        h_proposed = self.config_ca(h, u_p_next, stochastic_mask=False)
        h_next = h + u_local * (h_proposed - h)
        return h_next, u_p_next, r_p_next

    def _route_step(self, m, u, r, pulse, h, g_dir, theta):
        """One run tick: gate the wires with s(m), move the route wave, update m everywhere."""
        s = self.gate(m)
        g = g_dir * s.unsqueeze(2)  # (B, 1, 4, H, W): all four directions scaled together
        u_next, r_next, drive = self.media.step_input_with_drive(u, r, g, theta, pulse=pulse)
        m_next = self.mod_ca(m, torch.cat([u_next, h], dim=1), stochastic_mask=False)
        return m_next, u_next, r_next, drive

    def _encode_port_pulse(self, port_positions, grid_size, device):
        pos = port_positions.to(device=device, dtype=torch.long)
        if pos.dim() == 2:
            pos = pos.unsqueeze(1)
        B = pos.shape[0]
        ones = torch.ones((B, 1), device=device, dtype=torch.float32)
        return InputEncoder(self.pulse_radius).encode_batch(ones, pos, grid_size).to(device)

    def _state_fields(self, h, m, g_dir, theta):
        s = self.gate(m)
        return {"g": g_dir * s.unsqueeze(2), "g_dir": g_dir, "theta": theta, "gate": s, "h": h, "m": m}

    @torch.no_grad()
    def init_state(
        self,
        batch_size: int,
        grid_size: int | Tuple[int, int],
        device: Optional[torch.device] = None,
        port_positions: Optional[torch.Tensor] = None,
        dtype: torch.dtype = torch.float32,
    ) -> Dict[str, torch.Tensor]:
        """Episode state after configuration: wires laid down, modulator at rest, route channel empty."""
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
        B = int(batch_size)
        pulse_p0 = self._encode_port_pulse(port_positions, (H, W), device=device).to(dtype=dtype)
        no_pulse = torch.zeros_like(pulse_p0)
        zero_u = torch.zeros((B, 1, H, W), device=device, dtype=dtype)
        h = torch.zeros((B, self.hidden_dim, H, W), device=device, dtype=dtype)
        u_p, r_p = zero_u.clone(), zero_u.clone()
        for t in range(self.warmup_steps):
            h, u_p, r_p = self._beacon_step(h, u_p, r_p, pulse_p0 if t == 0 else no_pulse)
        g_dir, theta, _ = self.prop_gen(h)
        m = torch.zeros((B, self.mod_dim, H, W), device=device, dtype=dtype)
        return {"u": zero_u.clone(), "r": zero_u.clone(), **self._state_fields(h, m, g_dir, theta)}

    def step_state(
        self,
        state: Dict[str, torch.Tensor],
        pulse: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Advance one run tick (gate, route wave, modulator)."""
        u = state["u"]
        if pulse is None:
            pulse = torch.zeros_like(u)
        m, u_next, r_next, _ = self._route_step(state["m"], u, state["r"], pulse, state["h"], state["g_dir"], state["theta"])
        return {"u": u_next, "r": r_next, **self._state_fields(state["h"], m, state["g_dir"], state["theta"])}

    def encode_shared_pulse(self, bits, positions, grid_size, device):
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
        r_p = torch.zeros_like(u_p)
        do_ckpt = self.use_checkpoint and torch.is_grad_enabled() and not record_fields

        # Phase 1: configuration (wires).
        for t in range(Tw):
            pp = pulse_p0 if t == 0 else no_pulse
            if do_ckpt:
                h, u_p, r_p = checkpoint(self._beacon_step, h, u_p, r_p, pp, use_reentrant=False)
            else:
                h, u_p, r_p = self._beacon_step(h, u_p, r_p, pp)
        g_dir, theta, _ = self.prop_gen(h)

        # Phase 2: run (signal + gate waves, modulator closes wires).
        m = torch.zeros((B, self.mod_dim, H, W), device=device)
        u = torch.zeros_like(u_p)
        r = torch.zeros_like(u_p)
        u_steps: List[torch.Tensor] = []
        drive_peak: Optional[torch.Tensor] = None
        gate_min: Optional[torch.Tensor] = None
        for t in range(Tr):
            pulse = pulse0 if t == 0 else no_pulse
            if do_ckpt:
                m, u, r, drive = checkpoint(self._route_step, m, u, r, pulse, h, g_dir, theta, use_reentrant=False)
            else:
                m, u, r, drive = self._route_step(m, u, r, pulse, h, g_dir, theta)
            u_steps.append(u)
            drive_peak = drive if drive_peak is None else torch.maximum(drive_peak, drive)
            s_t = self.gate(m)
            gate_min = s_t if gate_min is None else torch.minimum(gate_min, s_t)

        fields = self._state_fields(h, m, g_dir, theta)
        route_dh = m.abs().mean(dim=(1, 2, 3))  # modulator activity per episode (m starts at 0)
        idle = bits.sum(dim=1) < 0.5
        u_trace = torch.stack(u_steps, dim=1)  # (B, Tr, 1, H, W)
        decoded = self.decoder.decode(crop_port(u_trace, port_positions), eval_start=0)
        cell_peak = u_trace.amax(dim=1)
        coverage = cell_peak.mean(dim=(-3, -2, -1))
        mean_u = u_trace.mean(dim=(1, 2, 3, 4))

        result: Dict[str, object] = {
            **decoded,
            "u_trace": u_trace,
            "coverage": coverage,
            "mean_u": mean_u,
            "drive_peak": drive_peak,
            "port_drive": crop_port(drive_peak.unsqueeze(1), port_positions)[:, 0, 0],
            "route_dh": route_dh,
            "idle": idle,
            "gate_min": gate_min,  # (B, 1, H, W) most-closed s per cell over the run
            "port_positions": port_positions,
            "g": fields["g"],
            "g_dir": g_dir,
            "theta": theta,
            "final_state": {"u": u, "r": r, **fields},
        }
        if record_fields:
            result["history"] = {
                "h": h.detach().unsqueeze(1),
                "g": fields["g"].detach().unsqueeze(1),
                "theta": theta.detach().unsqueeze(1),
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


def sample_routing_batch(
    batch_size: int,
    grid_size: int | Tuple[int, int] = 64,
    *,
    seed: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample balanced (00, 10, 01, 11) episodes at the fixed A, B, P sites; target = A AND NOT B."""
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
    targets = LOGIC_TARGETS[TASK](bits[:, 0], bits[:, 1]).unsqueeze(1)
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


def routing_blob_from_model(model, extra=None):
    raise NotImplementedError("not recovered")


def routing_model_from_blob(
    blob: Dict[str, object],
    device: Optional[torch.device] = None,
) -> WaveguideRouter:
    spec = blob["spec"]
    if spec.get("arch") != ARCH:
        raise ValueError(
            f"checkpoint architecture {spec.get('arch', 'pre-v3')!r} is not {ARCH!r}; "
            "it cannot be loaded into the configuration + modulator transistor"
        )
    model = WaveguideRouter(
        hidden_dim=spec.get("hidden_dim", 16),
        mlp_dim=spec.get("mlp_dim", 64),
        mod_dim=spec.get("mod_dim", 8),
        warmup_steps=spec.get("warmup_steps", 64),
        route_steps=spec.get("route_steps", 64),
        pulse_radius=spec.get("pulse_radius", 1),
        g_max=spec.get("g_max", 0.78),
        theta_min=spec.get("theta_min", 0.35),
        theta_max=spec.get("theta_max", 0.90),
        default_g=spec.get("default_g", 0.65),
        default_theta=spec.get("default_theta", 0.50),
        event_threshold=spec.get("event_threshold", 0.5),
        mod_residual_scale=spec.get("mod_residual_scale", 0.1),
        mod_gate_bias=spec.get("mod_gate_bias", -4.0),
    )
    model.load_state_dict(blob["state_dict"], strict=True)
    model.prop_gen.g_head.bias.requires_grad_(False)
    model.prop_gen.theta_head.bias.requires_grad_(False)
    model.gate_head.bias.requires_grad_(False)
    if device is not None:
        model.to(device)
    model.eval()
    model._weights_loaded = True
    return model


class RollbackGuard:
    """Undo collapses: if batch accuracy falls a full case (0.25) below the best seen,
    restore the weights from the last step at that best, clear Adam's momentum (it was
    carrying the update that broke things) and cut the learning rate.

    The snapshot is refreshed on every step whose accuracy ties or beats the best, so
    progress since the last improvement is kept.
    """

    def __init__(self, drop: float = 0.25, lr_factor: float = 0.5, max_rollbacks: int = 10, min_lr: float = 1e-5):
        self.drop = float(drop)
        self.lr_factor = float(lr_factor)
        self.max_rollbacks = int(max_rollbacks)
        self.min_lr = float(min_lr)
        self.best_acc = -1.0
        self.snapshot: Optional[Dict[str, torch.Tensor]] = None
        self.snapshot_step = 0
        self.rollbacks = 0

    def check(self, acc: float, model: nn.Module, optimizer: torch.optim.Optimizer, step: int) -> Optional[str]:
        """Call with the batch accuracy of the current (pre-update) weights. Returns a log
        message if it rolled back (the caller should then skip this step's update)."""
        if acc >= self.best_acc - 1e-9:
            self.best_acc = max(self.best_acc, acc)
            self.snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}
            self.snapshot_step = step
            return None
        if self.snapshot is None or acc > self.best_acc - self.drop + 1e-9 or self.rollbacks >= self.max_rollbacks:
            return None
        model.load_state_dict(self.snapshot)
        optimizer.state.clear()
        for group in optimizer.param_groups:
            group["lr"] = max(self.min_lr, group["lr"] * self.lr_factor)
        self.rollbacks += 1
        lr_now = optimizer.param_groups[0]["lr"]
        return (
            f"Rollback {self.rollbacks}/{self.max_rollbacks} at step {step}: acc {acc:.3f} < best {self.best_acc:.3f}; "
            f"restored step {self.snapshot_step}, reset Adam, lr -> {lr_now:g}"
        )


def train_routing_job(*args, **kwargs):
    raise NotImplementedError("not recovered")
