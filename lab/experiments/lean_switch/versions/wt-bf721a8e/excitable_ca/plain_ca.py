"""Ablation of the wave switch: the same two phases with no medium, so no beacons and no learned fields.

  1. Setup (warmup_steps, 128): a setup CA sees the P, A, B and S sites directly (3x3 markers held every
     tick, one channel each), where the switch held beacons on its medium for the config CA to see spread.
  2. Run (route_steps, 96): a run CA starts from the setup CA's hidden state and sees A's and B's pulses
     (their bits on their sites), as the switch's run CA sees its A and B channels.

Both CAs output nothing but their own hidden-state update: no conductances, no thresholds, nothing for a
medium. P and S read the run CA's hidden channel 0 through a sigmoid, offset so a fresh model starts silent
(0.01) like the switch's dark medium, decoded by the switch's own OutputDecoder (fires above 0.05). Same
task, loss, layouts, curriculum and evaluation as the switch: train_routing_job builds this when medium="none".
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .media import ExcitableMediaSimulator, InputEncoder
from .model import HiddenCA, OutputDecoder, crop_port

ARCH_PLAIN = "plain_ca_no_medium_v2"
SITES = ("P", "A", "B", "S")  # setup CA inputs (the switch's beacon roles)
INPUTS = ("A", "B")            # run CA inputs
READ_BIAS = float(torch.logit(torch.tensor(0.01)))


class PlainCASwitch(nn.Module):
    def __init__(self, *, hidden_dim: int = 16, mlp_dim: int = 64, route_steps: int = 96, warmup_steps: int = 128,
                 ca_residual_scale: float = 0.1, pulse_radius: int = 1, event_threshold: float = 0.05,
                 decoder_logit_scale: float = 80.0, decoder_temporal_beta: float = 120.0,
                 decoder_spatial_beta: float = 160.0, use_checkpoint: bool = True, **ignored):
        super().__init__()
        from .routing import TASK
        self.logic = TASK
        self.medium = "none"
        self.hidden_dim, self.mlp_dim = int(hidden_dim), int(mlp_dim)
        self.route_steps, self.warmup_steps = int(route_steps), int(warmup_steps)
        self.ca_residual_scale = float(ca_residual_scale)
        self.pulse_radius = int(pulse_radius)
        self.event_threshold = float(event_threshold)
        self.decoder_logit_scale = float(decoder_logit_scale)
        self.decoder_temporal_beta = float(decoder_temporal_beta)
        self.decoder_spatial_beta = float(decoder_spatial_beta)
        self.use_checkpoint = bool(use_checkpoint)
        # The training loop logs these and sets surrogate options on .media; nothing here uses them.
        self.default_g, self.a_init_g = float(ignored.get("default_g", 0.65)), float(ignored.get("a_init_g", 0.4))
        self.media = ExcitableMediaSimulator()
        self.final_sharpness = float(self.media.final_sharpness)
        # Same CAs and inits as the switch: the setup CA starts non-zero (as its config CA, so the sites imprint
        # h from the first tick), the run CA starts as the identity (zero output), as its run CA.
        self.config_ca = HiddenCA(n_in=len(SITES), hidden_dim=self.hidden_dim, mlp_dim=self.mlp_dim,
                                  residual_scale=self.ca_residual_scale, zero_init_output=False)
        self.ca = HiddenCA(n_in=len(INPUTS), hidden_dim=self.hidden_dim, mlp_dim=self.mlp_dim,
                           residual_scale=self.ca_residual_scale)
        self.decoder = OutputDecoder(eval_start_frac=0.0, event_threshold=self.event_threshold,
                                     spatial_beta=self.decoder_spatial_beta,
                                     temporal_beta=self.decoder_temporal_beta, logit_scale=self.decoder_logit_scale)

    def spec(self) -> Dict[str, object]:
        return {"task": self.logic, "arch": ARCH_PLAIN, "medium": "none", "sites": list(SITES), "inputs": list(INPUTS),
                "hidden_dim": self.hidden_dim, "mlp_dim": self.mlp_dim, "route_steps": self.route_steps,
                "warmup_steps": self.warmup_steps, "pulse_radius": self.pulse_radius, "event_threshold": self.event_threshold,
                "decoder_logit_scale": self.decoder_logit_scale, "decoder_temporal_beta": self.decoder_temporal_beta,
                "decoder_spatial_beta": self.decoder_spatial_beta, "ca_residual_scale": self.ca_residual_scale}

    def set_sharpness(self, value: Optional[float] = None) -> None:
        pass  # no medium

    def readout(self, h: torch.Tensor) -> torch.Tensor:
        """(B, 1, H, W) in [0, 1]: what P and S read."""
        return torch.sigmoid(h[:, :1] + READ_BIAS)

    def encode_sites(self, positions, port_positions, grid_size, device) -> torch.Tensor:
        """(B, 4, H, W): the P, A, B and S sites (1 on each 3x3 window), one channel each."""
        from .routing import split_ports
        p, s = split_ports(port_positions, grid_size)
        pos = torch.stack([p, positions[:, 0], positions[:, 1], s], dim=1)
        ones = torch.ones((pos.shape[0], len(SITES)), device=device)
        return InputEncoder(self.pulse_radius).encode_batch(ones, pos, grid_size).to(device)

    def encode_inputs(self, bits, positions, grid_size, device) -> torch.Tensor:
        """(B, 2, H, W): A's and B's pulses (their bits on their sites)."""
        return InputEncoder(self.pulse_radius).encode_batch(bits, positions, grid_size).to(device)

    def setup(self, positions, port_positions, grid_size, device, steps=None, do_ckpt=False) -> torch.Tensor:
        """The setup phase: the setup CA's hidden state after warmup_steps ticks of the held sites."""
        sites = self.encode_sites(positions, port_positions, grid_size, device)
        h = torch.zeros((sites.shape[0], self.hidden_dim, *sites.shape[-2:]), device=device)
        for _ in range(self.warmup_steps if steps is None else int(steps)):
            h = checkpoint(self.config_ca, h, sites, use_reentrant=False) if do_ckpt else self.config_ca(h, sites)
        return h

    def forward(self, bits, positions, *, port_positions=None, grid_size=64, warmup_steps=None,
                route_steps=None, record_fields: bool = False) -> Dict[str, object]:
        from .routing import fixed_sink, fixed_sites, split_ports
        device = next(self.parameters()).device
        bits = bits.to(device=device, dtype=torch.float32)
        positions = positions.to(device=device, dtype=torch.long)
        B = bits.shape[0]
        H, W = (int(grid_size), int(grid_size)) if isinstance(grid_size, int) else (int(grid_size[0]), int(grid_size[1]))
        if port_positions is None:
            _, _, p_pos = fixed_sites((H, W))
            port_positions = torch.tensor([[p_pos, fixed_sink((H, W))]], dtype=torch.long).repeat(B, 1, 1)
        port_positions = port_positions.to(device=device, dtype=torch.long)
        p_port, s_port = split_ports(port_positions, (H, W))
        T = self.route_steps if route_steps is None else int(route_steps)
        do_ckpt = self.use_checkpoint and torch.is_grad_enabled() and not record_fields
        h = self.setup(positions, port_positions, (H, W), device, warmup_steps, do_ckpt)
        h_setup = h.detach() if record_fields else None
        inp = self.encode_inputs(bits, positions, (H, W), device)
        trace: List[torch.Tensor] = []
        hist: List[torch.Tensor] = []
        for _ in range(T):
            h = checkpoint(self.ca, h, inp, use_reentrant=False) if do_ckpt else self.ca(h, inp)
            trace.append(self.readout(h))
            if record_fields:
                hist.append(h.detach())
        u_trace = torch.stack(trace, dim=1)  # (B, T, 1, H, W)
        dec_p = self.decoder.decode(crop_port(u_trace, p_port), eval_start=0)
        dec_s = self.decoder.decode(crop_port(u_trace, s_port), eval_start=0)
        out = {k: torch.cat([dec_p[k], dec_s[k]], dim=1) for k in ("logits", "smooth_peak", "hard_peak", "active", "latency")}
        out.update({"u_trace": u_trace, "coverage": u_trace.amax(dim=1).mean(dim=(-3, -2, -1)),
                    "port_positions": port_positions, "final_state": {"h": h}})
        if record_fields:
            out["history"] = {"h": torch.stack(hist, dim=1), "h_setup": h_setup}
        return out
