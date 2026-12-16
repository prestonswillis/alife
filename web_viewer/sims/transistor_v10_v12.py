"""The two wave transistors before the sink (fa9f: single_ca_v10, 4072: config_plus_run_ca_v12).

Their code was never committed. Their weights use exactly v13's layer names with one channel fewer
(no sink S), so they are rebuilt on a private copy of the frozen v13 module (38d24db) with:
  v12: beacons (P, A, B), run channels (A, B, P); P is the only output.
  v10: the same run CA without the configuration network (its heads' biases hold the default medium).
Validated by reproducing each run's recorded score on its fixed layout (see verify step).
"""
from __future__ import annotations

import importlib.util
import sys
from typing import Dict, Optional

import torch

from .router import RouterSim

_MODS: Dict[str, object] = {}


def _copy_v13(tag: str):
    """A separate instance of the v13 routing module whose globals we can change."""
    if tag in _MODS:
        return _MODS[tag]
    base = importlib.import_module("web_viewer.sims.vendor.v13_switch.excitable_ca.routing")
    name = f"web_viewer.sims.vendor.v13_switch.excitable_ca.routing_{tag}"
    spec = importlib.util.spec_from_file_location(name, base.__file__)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "web_viewer.sims.vendor.v13_switch.excitable_ca"
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    mod.BEACON_ROLES = ("P", "A", "B")
    mod.CHANNELS = ("A", "B", "P")
    _MODS[tag] = mod
    return mod


def _subclass(mod, single_ca: bool):
    W = mod.WaveguideRouter
    InputEncoder, split_ports, crop_port = mod.InputEncoder, mod.split_ports, mod.crop_port

    class OldTransistor(W):
        def encode_beacons(self, port_positions, input_positions, grid_size, device):
            p_pos, _ = split_ports(port_positions.to(device=device, dtype=torch.long), grid_size)
            inp = input_positions.to(device=device, dtype=torch.long)
            pos = torch.stack([p_pos, inp[:, 0], inp[:, 1]], dim=1)
            ones = torch.ones((pos.shape[0], 3), device=device, dtype=torch.float32)
            return InputEncoder(self.pulse_radius).encode_batch(ones, pos, grid_size).to(device)

        def encode_inputs(self, bits, positions, grid_size, device, port_positions=None):
            pos = positions.to(device=device, dtype=torch.long)
            enc_ab = InputEncoder(self.pulse_radius).encode_batch(bits.to(device), pos, grid_size).to(device)
            if port_positions is None:
                marker = torch.zeros_like(enc_ab[:, :1])
            else:
                p_pos, _ = split_ports(port_positions.to(device=device, dtype=torch.long), grid_size)
                ones = torch.ones((p_pos.shape[0], 1), device=device, dtype=torch.float32)
                marker = InputEncoder(self.pulse_radius).encode_batch(ones, p_pos[:, None], grid_size).to(device)
            return torch.cat([enc_ab, marker], dim=1)

        def _configure(self, port_positions, input_positions, grid_size, device, steps, do_ckpt=False):
            if not single_ca:
                return super()._configure(port_positions, input_positions, grid_size, device, steps, do_ckpt)
            H, W_ = grid_size if isinstance(grid_size, tuple) else (grid_size, grid_size)
            B = port_positions.shape[0]
            # v10's own heads carry the default medium in their biases (g_head.bias ~ logit(default_g / g_max)),
            # so its baseline is zero, not the default logit.
            a_base = torch.zeros((B, 1, 4, H, W_), device=device)
            th_base = torch.zeros((B, 1, H, W_), device=device)
            return a_base, th_base

        @torch.no_grad()
        def forward(self, bits, positions, *, port_positions=None, grid_size=64, **_):
            device = next(self.parameters()).device
            H = W_ = int(grid_size)
            state = self.init_state(bits.shape[0], H, device=device, port_positions=port_positions,
                                    input_positions=positions)
            pulse0 = self.encode_inputs(bits, positions, (H, W_), device, port_positions=port_positions)
            h, u, r = state["h"], state["u"], state["r"]
            steps = []
            for t in range(self.route_steps):
                pulse = pulse0 if t == 0 else torch.zeros_like(pulse0)
                h, u, r, _ = self._tick(h, u, r, pulse, state["a_base"], state["th_base"])
                steps.append(u[:, :1])
            p_port, _ = split_ports(port_positions.to(device), (H, W_))
            dec = self.decoder.decode(crop_port(torch.stack(steps, dim=1), p_port), eval_start=0)
            return {"active": dec["active"]}

    return OldTransistor


def make(path, blob, dev, family):
    spec = dict(blob.get("spec") or {})
    single = spec.get("arch") == "single_ca_v10"
    mod = _copy_v13("v10" if single else "v12")
    cls = _subclass(mod, single)
    kw = {k: spec[k] for k in ("hidden_dim", "mlp_dim", "route_steps", "pulse_radius", "g_max", "theta_min",
                               "theta_max", "default_g", "default_theta", "event_threshold", "ca_residual_scale",
                               "final_sharpness") if k in spec}
    kw["warmup_steps"] = int(spec.get("warmup_steps", 0))
    model = cls(**kw, use_checkpoint=False)
    missing, unexpected = model.load_state_dict(blob["state_dict"], strict=False)
    allowed = ("config_ca.", "cfg_g_head.", "cfg_theta_head.") if single else ()
    bad = [k for k in missing if not k.startswith(allowed)]
    if bad or unexpected:
        raise ValueError(f"weights don't fit the rebuilt {spec.get('arch')}: missing {bad[:4]}, unexpected {unexpected[:4]}")
    sim = RouterSim(path, blob, dev, module=mod, family=family, model=model, cases="all")
    return sim
