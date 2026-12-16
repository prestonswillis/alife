"""Gradient-steered excitable multiplexer (demux/router).

Physics (excitable.step_guided):
  * Fixed 5-tick refractory FitzHugh-Nagumo medium.
  * Fixed smooth gate g = sigmoid((|grad phi| - gate_thresh) / gate_temp)
    confines excitation to regions where |grad phi| is active.
  * Downhill upwind advection along -grad(phi) drives packets one-way down
    the potential field (fixed alpha).

Learned component (ExcitableMux):
  * A local 3x3 recurrent CA (shared weights at every cell) reads the local
    port masks (source A, select B*S, cathode C1, cathode C2) and computes a
    scalar potential field phi(H, W).
  * Physics parameters (gate_thresh, gate_temp, alpha) are non-trainable
    constants; gate_thresh ramps from open (-0.20) to positive (+0.08) during
    early training so flat regions block pulses.

Task:
  * Anode A (left) launches binary packets when drive_a > 0 (silent when <= 0).
  * Anode B (junction) carries select signal S:
      S >= 0 -> route packets to Cathode 1 (top-right); Cathode 2 stays silent.
      S <  0 -> route packets to Cathode 2 (bottom-right); Cathode 1 stays silent.
  * Scored by phase-invariant best-lag causal matching between source A and the
    selected cathode over multiple pulses.

Nothing runs automatically on import.
"""

import hashlib
import math
import os
import random
import time
import uuid

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import excitable as ex

DRIVE_RANGE = 0.6
DEFAULT_HORIZON = 22
DEFAULT_PHI_STEPS = 14
DEFAULT_PHI_CHANNELS = 8
DEFAULT_INPUT_GAIN = 2.5
FIXED_ALPHA = 0.80
FIXED_GATE_TEMP = 0.06
GATE_THRESH_START = -0.35
GATE_THRESH_TARGET = 0.08
GATE_STEP_SIZE = 0.015
GATE_ADVANCE_ROUTE_ACC = 0.75
MIN_CAUSAL_LAG = 2
MAX_CAUSAL_LAG = 10
HELDOUT_SEED = 20241202
HELDOUT_N = 32


def mux_layout(world_size=24, gap=None):
    """Symmetric 1-to-2 multiplexer layout. Coordinates are (y, x)."""
    H = int(world_size)
    cx, cy = H // 2, H // 2
    g = max(4, H // 4) if gap is None else int(gap)
    dy = max(3, min(g - 1, cy - 2))
    source = (cy, max(2, cx - g))
    select = (cy, max(source[1] + 2, cx - 1))
    c1 = (max(2, cy - dy), min(H - 3, cx + g))
    c2 = (min(H - 3, cy + dy), min(H - 3, cx + g))
    return {
        "size": H,
        "source": source,
        "select": select,
        "c1": c1,
        "c2": c2,
        "radius": 2,
        "gap": g,
    }


def _normalise_layout(layout):
    out = dict(layout) if layout else mux_layout()
    out["size"] = int(out["size"])
    for key in ("source", "select", "c1", "c2"):
        out[key] = tuple(int(v) for v in out[key])
    out["radius"] = int(out.get("radius", 2))
    out["gap"] = int(out.get("gap", max(4, out["size"] // 4)))
    return out


def preview_phi(layout, select_s):
    """Analytical downhill waveguide from source to C1 (S>=0) or C2 (S<0).

    Used only in the viewer before a trained checkpoint is loaded.
    """
    lay = _normalise_layout(layout)
    H = lay["size"]
    yy, xx = torch.meshgrid(
        torch.arange(H, dtype=torch.float32),
        torch.arange(H, dtype=torch.float32),
        indexing="ij",
    )
    y0, x0 = lay["source"]
    y1, x1 = lay["c1"] if float(select_s) >= 0.0 else lay["c2"]
    dy, dx = float(y1 - y0), float(x1 - x0)
    length = max(1.0, math.hypot(dy, dx))
    t = ((yy - y0) * dy + (xx - x0) * dx) / length
    d_perp = torch.abs((yy - y0) * dx - (xx - x0) * dy) / length
    tube = torch.exp(-((d_perp / 2.2) ** 2)) * ((t >= -2.0) & (t <= length + 2.0)).float()
    return tube * (1.0 - t / length) * 4.0


def _inv_softplus(y):
    y = max(1e-4, float(y))
    return math.log(math.expm1(y))


def _guided_tick(u, v, phi, stim, alpha, gate_thresh, gate_temp):
    return ex.step_guided(
        u, v, phi, stim, alpha=alpha, gate_thresh=gate_thresh, gate_temp=gate_temp,
    )


class ExcitableMux(torch.nn.Module):
    """Local 3x3 potential CA driving the fixed gated FHN medium."""

    def __init__(self, layout=None, horizon=DEFAULT_HORIZON, phi_steps=DEFAULT_PHI_STEPS,
                 phi_channels=DEFAULT_PHI_CHANNELS, input_gain=DEFAULT_INPUT_GAIN,
                 gate_thresh=GATE_THRESH_START, gate_temp=FIXED_GATE_TEMP, alpha=FIXED_ALPHA):
        super().__init__()
        self.layout = _normalise_layout(layout)
        self.horizon = int(horizon)
        self.phi_steps = int(phi_steps)
        self.phi_channels = int(phi_channels)
        self.input_gain = float(input_gain)

        in_ch = 4 + self.phi_channels
        self.phi_conv1 = torch.nn.Conv2d(in_ch, 16, kernel_size=3, padding=1)
        self.phi_conv2 = torch.nn.Conv2d(16, self.phi_channels, kernel_size=1)
        with torch.no_grad():
            self.phi_conv1.weight.normal_(0.0, 0.12)
            self.phi_conv1.bias.zero_()
            # Near-zero residual output init so phi starts nearly flat and step-0
            # pulses reach both cathodes on every seed (strong initial gradients).
            self.phi_conv2.weight.normal_(0.0, 0.002)
            self.phi_conv2.bias.zero_()

        # Fixed (non-trainable) physics parameters stored as buffers so checkpoints
        # carry the exact values and only the local phi CA weights are learned.
        self.register_buffer("_gate_thresh", torch.tensor(float(gate_thresh), dtype=torch.float32))
        self.register_buffer("_gate_temp", torch.tensor(float(gate_temp), dtype=torch.float32))
        self.register_buffer("_alpha", torch.tensor(float(alpha), dtype=torch.float32))

        H = self.layout["size"]
        r = self.layout["radius"]
        self.register_buffer("source_mask", ex.point_stimulus(H, 1.0, self.layout["source"], radius=r))
        self.register_buffer("select_mask", ex.point_stimulus(H, 1.0, self.layout["select"], radius=1))
        self.register_buffer("c1_mask", ex.point_stimulus(H, 1.0, self.layout["c1"], radius=1))
        self.register_buffer("c2_mask", ex.point_stimulus(H, 1.0, self.layout["c2"], radius=1))
        self._weights_loaded = False

    @property
    def gate_thresh(self):
        return self._gate_thresh

    @property
    def gate_temp(self):
        return self._gate_temp

    @property
    def alpha(self):
        return self._alpha

    def set_gate_thresh(self, value):
        with torch.no_grad():
            self._gate_thresh.fill_(float(value))

    def spec(self):
        return {
            "layout": dict(self.layout),
            "horizon": self.horizon,
            "phi_steps": self.phi_steps,
            "phi_channels": self.phi_channels,
            "input_gain": self.input_gain,
            "gate_thresh": float(self._gate_thresh.item()),
            "gate_temp": float(self._gate_temp.item()),
            "alpha": float(self._alpha.item()),
        }

    def compute_phi(self, select_s):
        """Run the local 3x3 potential CA for `phi_steps` ticks. Returns (B, H, W)."""
        if not torch.is_tensor(select_s):
            select_s = torch.tensor([float(select_s)], dtype=torch.float32, device=self.source_mask.device)
        if select_s.ndim == 0:
            select_s = select_s.unsqueeze(0)
        B = select_s.shape[0]
        H = self.layout["size"]
        dev = self.source_mask.device
        src = self.source_mask.expand(B, 1, H, H)
        sel = select_s.to(dev).view(B, 1, 1, 1) * self.select_mask.expand(B, 1, H, H)
        c1 = self.c1_mask.expand(B, 1, H, H)
        c2 = self.c2_mask.expand(B, 1, H, H)
        ports = torch.cat([src, sel, c1, c2], dim=1)

        z = torch.zeros(B, self.phi_channels, H, H, dtype=torch.float32, device=dev)
        for _ in range(self.phi_steps):
            h = F.silu(self.phi_conv1(torch.cat([ports, z], dim=1)))
            z = z + 0.25 * self.phi_conv2(h)
        return z[:, 0]

    def forward(self, a, s):
        """Roll out gated excitable packets down phi(s).

        Returns (c1_trace, c2_trace, phi, src_trace), each trace of shape (B, T).
        """
        dev = self.source_mask.device
        a = a.to(dev, torch.float32)
        s = s.to(dev, torch.float32)
        B = a.shape[0]
        H = self.layout["size"]

        phi = self.compute_phi(s)
        u0, v0 = ex.rest_field(H, device=dev)
        u = u0.expand(B, H, H).clone()
        v = v0.expand(B, H, H).clone()

        alpha = self.alpha
        gate_thresh = self.gate_thresh
        gate_temp = self.gate_temp

        # Anode A's current goes through the same smooth |grad phi| gate as the
        # medium: where the hill is too flat at the source, A cannot launch a packet.
        # phi is fixed for the whole rollout, so this gate is computed once.
        gy, gx = ex.grad_phi(phi)
        gmag = torch.sqrt(gx * gx + gy * gy + 1e-8)
        source_gate = torch.sigmoid((gmag - gate_thresh) / gate_temp)

        amp = torch.clamp(a, min=0.0) * self.input_gain
        stim = amp.view(B, 1, 1) * self.source_mask.unsqueeze(0) * source_gate

        src_y, src_x = self.layout["source"]
        c1_y, c1_x = self.layout["c1"]
        c2_y, c2_x = self.layout["c2"]
        src_tr, c1_tr, c2_tr = [], [], []
        for _ in range(self.horizon):
            u, v = checkpoint(
                _guided_tick, u, v, phi, stim, alpha, gate_thresh, gate_temp,
                use_reentrant=False,
            )
            src_tr.append(u[:, src_y, src_x])
            c1_tr.append(u[:, c1_y, c1_x])
            c2_tr.append(u[:, c2_y, c2_x])
        return (
            torch.stack(c1_tr, dim=1),
            torch.stack(c2_tr, dim=1),
            phi,
            torch.stack(src_tr, dim=1),
        )


# ------------------------------------------------------------------ loss & eval

def mux_targets(a, s):
    """Binary targets (target_c1, target_c2) for packet drive `a` and select `s`."""
    packet_on = (a > 0.05).float()
    t1 = packet_on * (s >= 0.0).float()
    t2 = packet_on * (s < 0.0).float()
    return t1, t2


def _best_lag_causal_bce(cathode_trace, src_trace, lag_min=MIN_CAUSAL_LAG, lag_max=MAX_CAUSAL_LAG):
    """Phase-invariant causal BCE: min over positive lags tau of BCE(cathode(t), src(t - tau)).

    Returns (best_bce_per_sample, best_lag_per_sample), each shape (B,).
    """
    T = int(cathode_trace.shape[1])
    lo = max(1, min(int(lag_min), T - 1))
    hi = max(lo, min(int(lag_max), T - 2))
    src_prob = torch.sigmoid(3.0 * src_trace.detach())
    per_lag = []
    lags = list(range(lo, hi + 1))
    for tau in lags:
        logits = 3.0 * cathode_trace[:, tau:]
        target = src_prob[:, :-tau]
        per_lag.append(F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean(dim=1))
    stacked = torch.stack(per_lag, dim=1)  # (B, n_lags)
    best_vals, best_idx = stacked.min(dim=1)
    lag_tensor = torch.tensor(lags, device=cathode_trace.device, dtype=torch.float32)
    return best_vals, lag_tensor[best_idx]


def mux_loss(c1_trace, c2_trace, phi, a, s, src_trace=None):
    """Phase-invariant causal source-matching loss + silence on unselected/off exits.

    For ON trials:
      - Selected cathode must match source(t - tau) at its best positive lag tau > 0.
      - Unselected cathode must stay silent across all ticks.
      - Source A itself must stay live (prevents shutting off source_gate as a shortcut).
    For OFF trials:
      - Both cathodes must stay silent across all ticks.
    """
    t1, t2 = mux_targets(a, s)
    zeros = torch.zeros_like(c1_trace)
    sil1 = F.binary_cross_entropy_with_logits(3.0 * c1_trace, zeros, reduction="none").mean(dim=1)
    sil2 = F.binary_cross_entropy_with_logits(3.0 * c2_trace, zeros, reduction="none").mean(dim=1)

    if src_trace is None:
        # Legacy fallback if called without src_trace
        peak1 = c1_trace.max(dim=1).values
        peak2 = c2_trace.max(dim=1).values
        bce = 0.5 * (
            F.binary_cross_entropy_with_logits(3.0 * peak1, t1)
            + F.binary_cross_entropy_with_logits(3.0 * peak2, t2)
        )
        reg = 1e-4 * (phi ** 2).mean()
        return bce + reg, bce

    match1, _ = _best_lag_causal_bce(c1_trace, src_trace)
    match2, _ = _best_lag_causal_bce(c2_trace, src_trace)

    loss1 = t1 * match1 + (1.0 - t1) * sil1
    loss2 = t2 * match2 + (1.0 - t2) * sil2
    route_bce = 0.5 * (loss1 + loss2).mean()

    # Keep source A firing on ON trials across both halves of the horizon so the
    # model cannot cheat by closing source_gate at A to make src_trace flat.
    packet_on = (a > 0.05).float()
    T = int(src_trace.shape[1])
    if T >= 12:
        mid = T // 2
        s_peak_a = src_trace[:, :mid].max(dim=1).values
        s_peak_b = src_trace[:, mid:].max(dim=1).values
        src_live = 0.5 * (
            F.binary_cross_entropy_with_logits(3.0 * s_peak_a, packet_on)
            + F.binary_cross_entropy_with_logits(3.0 * s_peak_b, packet_on)
        )
    else:
        s_peak = src_trace.max(dim=1).values
        src_live = F.binary_cross_entropy_with_logits(3.0 * s_peak, packet_on)

    bce = route_bce + 0.25 * src_live
    reg = 1e-4 * (phi ** 2).mean()
    return bce + reg, bce


def sample_quadrant_pairs(n=HELDOUT_N, seed=None):
    """Balanced (a, s) pairs across all 4 regimes: (off/on) x (C1/C2)."""
    rng = random.Random(seed) if seed is not None else random.Random()
    pairs = []
    q = max(1, n // 4)
    for _ in range(q):
        pairs.append((rng.uniform(-DRIVE_RANGE, -0.15), rng.uniform(0.15, DRIVE_RANGE)))
        pairs.append((rng.uniform(-DRIVE_RANGE, -0.15), rng.uniform(-DRIVE_RANGE, -0.15)))
        pairs.append((rng.uniform(0.20, DRIVE_RANGE), rng.uniform(0.15, DRIVE_RANGE)))
        pairs.append((rng.uniform(0.20, DRIVE_RANGE), rng.uniform(-DRIVE_RANGE, -0.15)))
    while len(pairs) < n:
        pairs.append((rng.uniform(0.20, DRIVE_RANGE), rng.choice([-0.4, 0.4])))
    return pairs[:n]


@torch.no_grad()
def evaluate(model, n=HELDOUT_N, seed=HELDOUT_SEED):
    """Held-out packet routing accuracy (sustained over both halves), active-route acc, BCE, and lag."""
    was_training = model.training
    model.eval()
    pairs = sample_quadrant_pairs(n, seed)
    a = torch.tensor([p[0] for p in pairs], dtype=torch.float32)
    s = torch.tensor([p[1] for p in pairs], dtype=torch.float32)
    c1_tr, c2_tr, phi, src_tr = model(a, s)
    _, bce = mux_loss(c1_tr, c2_tr, phi, a, s, src_trace=src_tr)
    t1, t2 = mux_targets(a, s)
    T = int(c1_tr.shape[1])
    if T >= 12:
        mid = T // 2
        f1_sustained = (c1_tr[:, :mid].max(dim=1).values > 0.0) & (c1_tr[:, mid:].max(dim=1).values > 0.0)
        f2_sustained = (c2_tr[:, :mid].max(dim=1).values > 0.0) & (c2_tr[:, mid:].max(dim=1).values > 0.0)
        f1_any = c1_tr.max(dim=1).values > 0.0
        f2_any = c2_tr.max(dim=1).values > 0.0
        ok1 = torch.where(t1 > 0.5, f1_sustained, ~f1_any)
        ok2 = torch.where(t2 > 0.5, f2_sustained, ~f2_any)
        exact = (ok1 & ok2).float()
    else:
        f1 = (c1_tr.max(dim=1).values > 0.0).float()
        f2 = (c2_tr.max(dim=1).values > 0.0).float()
        exact = ((f1 == t1) & (f2 == t2)).float()
    acc = float(exact.mean().item())
    on_mask = a > 0.05
    route_acc = float(exact[on_mask].mean().item()) if on_mask.any() else 0.0
    if on_mask.any():
        sel_tr = torch.where((s[on_mask] >= 0.0).unsqueeze(1), c1_tr[on_mask], c2_tr[on_mask])
        _, best_lags = _best_lag_causal_bce(sel_tr, src_tr[on_mask])
        mean_lag = float(best_lags.mean().item())
    else:
        mean_lag = 0.0
    model.train(was_training)
    return {"acc": acc, "route_acc": route_acc, "bce": float(bce.item()), "lag": mean_lag}


# ---------------------------------------------------------------- checkpoints

def gene_code(blob):
    digest = hashlib.sha1()
    sd = blob.get("state_dict", {})
    for key in sorted(sd):
        val = sd[key]
        if torch.is_tensor(val):
            digest.update(key.encode())
            digest.update(val.detach().cpu().contiguous().numpy().tobytes())
    return "M-" + digest.hexdigest()[:6].upper()


def blob_from_model(model, extra=None):
    blob = {
        "_excitable_mux": True,
        "spec": model.spec(),
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
    }
    blob["gene_code"] = gene_code(blob)
    if extra:
        blob.update(extra)
    return blob


def model_from_blob(blob):
    spec = blob["spec"]
    sd = dict(blob["state_dict"])
    # Backward compatibility with older checkpoints that stored raw_* trainable physics params.
    if "raw_gate_thresh" in sd and "_gate_thresh" not in sd:
        sd["_gate_thresh"] = sd.pop("raw_gate_thresh").detach().clone()
    if "raw_gate_temp" in sd and "_gate_temp" not in sd:
        sd["_gate_temp"] = 0.02 + F.softplus(sd.pop("raw_gate_temp").detach().clone())
    if "raw_alpha" in sd and "_alpha" not in sd:
        sd["_alpha"] = F.softplus(sd.pop("raw_alpha").detach().clone())
    model = ExcitableMux(
        layout=spec["layout"],
        horizon=spec["horizon"],
        phi_steps=spec["phi_steps"],
        phi_channels=spec["phi_channels"],
        input_gain=spec.get("input_gain", DEFAULT_INPUT_GAIN),
        gate_thresh=spec.get("gate_thresh", GATE_THRESH_TARGET),
        gate_temp=spec.get("gate_temp", FIXED_GATE_TEMP),
        alpha=spec.get("alpha", FIXED_ALPHA),
    )
    model.load_state_dict(sd, strict=True)
    model.eval()
    model._weights_loaded = True
    return model


def compatible(model, other):
    return (
        isinstance(other, ExcitableMux)
        and model.phi_channels == other.phi_channels
        and model.layout["size"] == other.layout["size"]
    )


# -------------------------------------------------------------------- training

def train_mux_job(layout=None, steps=200, batch=16, lr=3e-3, horizon=DEFAULT_HORIZON,
                  heldout_n=HELDOUT_N, seed_model=None, status_writer=None,
                  save_dir="data", run_id=None, gate_step=GATE_STEP_SIZE):
    """Train the gradient-steered excitable multiplexer and report as a viewer job."""
    status = status_writer or (lambda update, path=None: None)
    run_id = run_id or uuid.uuid4().hex[:4]
    torch.manual_seed(int(run_id, 16) if all(c in "0123456789abcdef" for c in run_id) else 0)

    lay = _normalise_layout(layout)
    model = ExcitableMux(layout=lay, horizon=horizon)
    warm = ""
    if seed_model is not None and compatible(model, seed_model):
        model.load_state_dict(seed_model.state_dict(), strict=True)
        warm = "  (warm-started)"
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr))

    cur_gate = float(model.gate_thresh.item()) if warm else float(GATE_THRESH_START)
    model.set_gate_thresh(cur_gate)

    start = evaluate(model, n=heldout_n)
    print(
        f"Excitable mux training {run_id}: world={lay['size']} horizon={horizon} steps={steps} "
        f"batch={batch} lr={lr:g}  target=causal-mux(A->C1 if S>=0 else C2)  "
        f"fixed(alpha={FIXED_ALPHA:.2f}, temp={FIXED_GATE_TEMP:.2f}, "
        f"gate={cur_gate:+.2f}->{GATE_THRESH_TARGET:+.2f} +{gate_step:.3f}@route>={GATE_ADVANCE_ROUTE_ACC:.2f}){warm}"
    )
    print(
        f"Held-out test: {heldout_n} balanced pairs (seed {HELDOUT_SEED}). "
        f"Silent baseline acc=0.500 (route_acc=0.000). Start acc={start['acc']:.3f} route={start['route_acc']:.3f}."
    )
    status({
        "run": run_id, "status": "running", "gen": 0, "total": steps,
        "notes": f"mux A->C1/C2 causal, fixed physics (gate->{GATE_THRESH_TARGET:+.2f}), horizon {horizon}",
    })

    best_gate = cur_gate - 1e-6
    best_score = -1.0
    best_bce = float("inf")
    best_path = None
    t0 = time.time()
    try:
        for step in range(1, steps + 1):
            pairs = sample_quadrant_pairs(batch)
            a = torch.tensor([p[0] for p in pairs], dtype=torch.float32)
            s = torch.tensor([p[1] for p in pairs], dtype=torch.float32)
            c1_tr, c2_tr, phi, src_tr = model(a, s)
            loss, _ = mux_loss(c1_tr, c2_tr, phi, a, s, src_trace=src_tr)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            metrics = evaluate(model, n=heldout_n)
            score = metrics["acc"]
            bce = metrics["bce"]
            err = 1.0 - score
            print(
                f"Step {step}/{steps}  loss={loss.item():.3f}  acc={score:.3f}  "
                f"route={metrics['route_acc']:.3f}  bce={bce:.3f}  lag={metrics['lag']:.1f}  "
                f"gate=({cur_gate:+.3f},{float(model.gate_temp):.3f})  "
                f"alpha={float(model.alpha):.2f}  {(time.time() - t0) / step:.2f}s/step"
            )
            status({
                "run": run_id, "status": "running", "gen": step, "total": steps,
                "best": score, "deps": bce, "rmsd": err,
                "pmin": score, "pmax": score,
                "hist_row": [step, score, bce, err, score, score],
                "notes": f"mux {run_id} route={metrics['route_acc']:.2f} g={cur_gate:+.2f}",
            })

            os.makedirs(save_dir, exist_ok=True)
            path = os.path.join(save_dir, f"cnn_field_{run_id}_gen{step}_{score:.6f}.pt")
            torch.save(blob_from_model(model, {"metrics": metrics, "step": step, "run": run_id}), path)
            # Prefer higher gate_thresh (harder/tighter gate), then higher acc, then lower BCE.
            if (
                cur_gate > best_gate + 1e-6
                or (abs(cur_gate - best_gate) <= 1e-6 and (score > best_score or (score == best_score and bce < best_bce)))
            ):
                best_gate = cur_gate
                best_score = score
                best_bce = bce
                best_path = path

            # Advance the fixed gate threshold only when routing is already working.
            if gate_step > 0.0 and cur_gate < GATE_THRESH_TARGET and metrics["route_acc"] >= GATE_ADVANCE_ROUTE_ACC:
                cur_gate = min(float(GATE_THRESH_TARGET), cur_gate + float(gate_step))
                model.set_gate_thresh(cur_gate)
    finally:
        status({"status": "done", "best": best_score, "notes": f"mux {run_id}"})
    print(f"Best acc {best_score:.4f}  bce {best_bce:.4f}  gate {best_gate:+.3f}  silent 0.500  saved {best_path}")
    return best_path
