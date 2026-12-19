"""XOR training, evaluation, grid-size generalization, and checkpointing (V1.0)."""

from __future__ import annotations

import hashlib
import os
import re
import time
import uuid
from typing import Callable, Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .media import InputEncoder
from .model import LearnedCAExcitableSystem

XOR_INPUT_NAMES = ("A", "B")
XOR_OUTPUT_NAMES = ("Y",)

DEFAULT_GRID_SIZE = 64
DEFAULT_HIDDEN_DIM = 16
DEFAULT_MLP_DIM = 64
DEFAULT_UNROLL_STEPS = 64
DEFAULT_BATCH_SIZE = 16
DEFAULT_LR = 1e-3
DEFAULT_TRAINING_EPISODES = 100_000

HELDOUT_SEED = 20261203
HELDOUT_N = 32


def sample_xor_batch(
    batch_size: int,
    grid_size: int | Tuple[int, int] = DEFAULT_GRID_SIZE,
    *,
    seed: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample balanced binary XOR episodes with independently randomized (A, B) locations.

    Returns:
        bits: (B, 2) float32 in {0.0, 1.0}
        targets: (B, 1) float32 in {0.0, 1.0} (A XOR B)
        positions: (B, 2, 2) int64 random (y, x) coordinates
    """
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
    targets = ((bits[:, 0] + bits[:, 1]) == 1.0).to(torch.float32).unsqueeze(1)
    positions = InputEncoder.sample_positions(batch_size, 2, grid_size, generator=gen)
    port_positions = InputEncoder.sample_positions(batch_size, 1, grid_size, generator=gen)[:, 0, :]

    if device is not None:
        bits = bits.to(device)
        targets = targets.to(device)
        positions = positions.to(device)
        port_positions = port_positions.to(device)
    return bits, targets, positions, port_positions


def xor_loss(
    out: Dict[str, object],
    targets: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable BCE loss over the full grid (z_window) or channel-wide logits."""
    z_window = out.get("z_window")
    if z_window is not None:
        B, Tw, n_out, H, W = z_window.shape
        tgt = targets.to(z_window.device, z_window.dtype).view(B, 1, n_out, 1, 1).expand(B, Tw, n_out, H, W)
        bce = F.binary_cross_entropy_with_logits(z_window, tgt)
        return bce, bce
    logits = out["logits"]
    bce = F.binary_cross_entropy_with_logits(logits, targets.to(logits.device, logits.dtype))
    return bce, bce


@torch.no_grad()
def evaluate_xor(
    model: LearnedCAExcitableSystem,
    *,
    n: int = HELDOUT_N,
    grid_size: int | Tuple[int, int] = DEFAULT_GRID_SIZE,
    steps: Optional[int] = None,
    seed: int = HELDOUT_SEED,
    batch_size: int = 16,
) -> Dict[str, float]:
    """Evaluate position-invariant XOR accuracy, per-quadrant accuracy, BCE, and latency."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device

    bits_all, targets_all, pos_all, port_all = sample_xor_batch(n, grid_size, seed=seed, device=device)
    ok_list = []
    bce_sum = 0.0
    latencies = []
    n_total = bits_all.shape[0]

    for start in range(0, n_total, max(1, int(batch_size))):
        end = min(n_total, start + max(1, int(batch_size)))
        b = bits_all[start:end]
        tgt = targets_all[start:end]
        pos = pos_all[start:end]
        port = port_all[start:end]
        out = model(b, pos, port_positions=port, grid_size=grid_size, steps=steps)
        _, bce = xor_loss(out, tgt)
        bce_sum += float(bce.item()) * (end - start)
        active = out["active"]
        ok_list.append((active == tgt).to(torch.float32).squeeze(1))
        lat = out["latency"].squeeze(1)
        pos_mask = (tgt.squeeze(1) > 0.5) & (lat >= 0)
        if pos_mask.any():
            latencies.append(lat[pos_mask].to(torch.float32))

    ok = torch.cat(ok_list, dim=0)
    a_on = bits_all[:, 0] > 0.5
    b_on = bits_all[:, 1] > 0.5

    def _q_acc(mask: torch.Tensor) -> float:
        return float(ok[mask].mean().item()) if mask.any() else 0.0

    mean_latency = float(torch.cat(latencies).mean().item()) if latencies else 0.0
    model.train(was_training)
    return {
        "acc": float(ok.mean().item()),
        "q00": _q_acc((~a_on) & (~b_on)),
        "q10": _q_acc(a_on & (~b_on)),
        "q01": _q_acc((~a_on) & b_on),
        "q11": _q_acc(a_on & b_on),
        "bce": bce_sum / max(1, n_total),
        "latency": mean_latency,
    }


@torch.no_grad()
def evaluate_grid_generalization(
    model: LearnedCAExcitableSystem,
    grid_sizes: Sequence[int] = (32, 64, 96, 128),
    *,
    n: int = 16,
    seed: int = HELDOUT_SEED,
) -> Dict[int, Dict[str, float]]:
    """Experiment C: evaluate the exact same transition rule across grid sizes."""
    return {
        int(g): evaluate_xor(model, n=n, grid_size=int(g), seed=seed + int(g))
        for g in grid_sizes
    }


# ---------------------------------------------------------------- checkpoints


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
    return "CA-" + digest.hexdigest()[:6].upper()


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
    match = re.search(r"cnn_field_([A-Za-z0-9]+)_gen(\d+)_", name)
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


def blob_from_model(
    model: LearnedCAExcitableSystem,
    extra: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    blob: Dict[str, object] = {
        "_learned_ca_excitable": True,
        "version": "1.0",
        "spec": model.spec(),
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
    }
    blob["gene_code"] = gene_code(blob)
    if extra:
        blob.update(extra)
    run = blob.get("run")
    step = blob.get("step")
    if run is not None and step is not None:
        blob["checkpoint_id"] = f"{run}-{int(step)}"
    else:
        blob["checkpoint_id"] = blob["gene_code"]
    return blob


def model_from_blob(
    blob: Dict[str, object],
    device: Optional[torch.device] = None,
) -> LearnedCAExcitableSystem:
    spec = blob["spec"]
    model = LearnedCAExcitableSystem(
        input_names=spec.get("input_names", XOR_INPUT_NAMES),
        output_names=spec.get("output_names", XOR_OUTPUT_NAMES),
        hidden_dim=spec.get("hidden_dim", DEFAULT_HIDDEN_DIM),
        mlp_dim=spec.get("mlp_dim", DEFAULT_MLP_DIM),
        unroll_steps=spec.get("unroll_steps", DEFAULT_UNROLL_STEPS),
        pulse_radius=spec.get("pulse_radius", 1),
        fire_rate=spec.get("fire_rate", 1.0),
        init_h_noise=spec.get("init_h_noise", 0.0),
        g_max=spec.get("g_max", 0.78),
        theta_min=spec.get("theta_min", 0.35),
        theta_max=spec.get("theta_max", 0.90),
        default_g=spec.get("default_g", 0.65),
        default_theta=spec.get("default_theta", 0.50),
        learn_directional=spec.get("learn_directional", True),
        learn_threshold=spec.get("learn_threshold", True),
        learn_refractory=spec.get("learn_refractory", False),
        direct_output=spec.get("direct_output", False),
        wave_g=spec.get("wave_g", 0.65),
        wave_theta=spec.get("wave_theta", 0.50),
        eval_start_frac=spec.get("eval_start_frac", 0.25),
        event_threshold=spec.get("event_threshold", 0.5),
    )
    model.load_state_dict(blob["state_dict"], strict=True)
    model.out_gen.head.bias.requires_grad_(False)
    if device is not None:
        model.to(device)
    model.eval()
    model._weights_loaded = True
    return model


def compatible(model: LearnedCAExcitableSystem, other: object) -> bool:
    return (
        isinstance(other, LearnedCAExcitableSystem)
        and model.n_in == other.n_in
        and model.n_out == other.n_out
        and model.hidden_dim == other.hidden_dim
        and model.mlp_dim == other.mlp_dim
        and model.learn_directional == other.learn_directional
        and model.learn_threshold == other.learn_threshold
        and model.learn_refractory == other.learn_refractory
        and model.hidden_ca.perception.in_channels == other.hidden_ca.perception.in_channels
    )


# -------------------------------------------------------------------- training


def train_xor_job(
    *,
    grid_size: int = DEFAULT_GRID_SIZE,
    steps: Optional[int] = None,
    episodes: int = DEFAULT_TRAINING_EPISODES,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    unroll_steps: int = DEFAULT_UNROLL_STEPS,
    hidden_dim: int = DEFAULT_HIDDEN_DIM,
    mlp_dim: int = DEFAULT_MLP_DIM,
    eval_every: int = 10,
    save_every: int = 25,
    heldout_n: int = HELDOUT_N,
    seed_model: Optional[LearnedCAExcitableSystem] = None,
    status_writer: Optional[Callable[[Dict[str, object]], None]] = None,
    save_dir: str = "data",
    run_id: Optional[str] = None,
    device: Optional[torch.device] = None,
) -> Optional[str]:
    """Train the V1.0 Learned CA with Excitable-Media Interfaces on XOR (A ^ B -> Y).

    Every episode pulses A and B into a fixed input wave. P is only the cell
    where Y is read, from tick 62 through 63 of a 64-tick episode.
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

    total_steps = int(steps) if steps is not None else max(1, int(episodes) // max(1, int(batch_size)))
    model = LearnedCAExcitableSystem(
        input_names=XOR_INPUT_NAMES,
        output_names=XOR_OUTPUT_NAMES,
        hidden_dim=hidden_dim,
        mlp_dim=mlp_dim,
        unroll_steps=unroll_steps,
    ).to(device)

    warm = ""
    if seed_model is not None and compatible(model, seed_model):
        model.load_state_dict(seed_model.state_dict(), strict=True)
        warm = "  (warm-started)"

    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr))

    start = evaluate_xor(model, n=heldout_n, grid_size=grid_size, steps=unroll_steps)
    print(
        f"Learned CA Excitable XOR {run_id}: "
        f"grid={grid_size}x{grid_size} hidden={hidden_dim} unroll={unroll_steps} "
        f"steps={total_steps} batch={batch_size} lr={lr:g} device={device} "
        f"output={'direct' if model.direct_output else 'wave'} inputs=wave "
        f"g={model.wave_g:.2f} theta={model.wave_theta:.2f} score=full-grid "
        f"score_from={model.eval_start_frac:.3f} decay=per-channel head_std=1{warm}"
    )
    print(
        f"Held-out test: {heldout_n} balanced episodes (seed {HELDOUT_SEED}, randomized A/B/P positions). "
        f"Silent=0.500, OR=0.750, XOR=1.000. "
        f"Start acc={start['acc']:.3f} (00={start['q00']:.2f} 10={start['q10']:.2f} "
        f"01={start['q01']:.2f} 11={start['q11']:.2f})."
    )
    status({
        "run": run_id,
        "status": "running",
        "gen": 0,
        "total": total_steps,
        "kind": "xor",
        "notes": f"xor {run_id} (V1.0 {grid_size}x{grid_size} h={hidden_dim})",
    })

    best_score = -1.0
    best_bce = float("inf")
    best_path: Optional[str] = None
    last_metrics = start
    t0 = time.time()
    os.makedirs(save_dir, exist_ok=True)

    try:
        for step in range(1, total_steps + 1):
            bits, targets, positions, port_positions = sample_xor_batch(batch_size, grid_size, device=device)
            out = model(bits, positions, port_positions=port_positions, grid_size=grid_size, steps=unroll_steps)
            loss, _ = xor_loss(out, targets)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            should_eval = (step == 1) or (step % max(1, int(eval_every)) == 0) or (step == total_steps)
            if should_eval:
                last_metrics = evaluate_xor(model, n=heldout_n, grid_size=grid_size, steps=unroll_steps)
                score = last_metrics["acc"]
                bce = last_metrics["bce"]
                err = 1.0 - score
                ep_count = step * int(batch_size)
                print(
                    f"Step {step}/{total_steps} (ep {ep_count})  loss={loss.item():.3f}  "
                    f"acc={score:.3f}  (00={last_metrics['q00']:.2f} 10={last_metrics['q10']:.2f} "
                    f"01={last_metrics['q01']:.2f} 11={last_metrics['q11']:.2f})  "
                    f"bce={bce:.3f}  lat={last_metrics['latency']:.1f}  "
                    f"{(time.time() - t0) / step:.2f}s/step"
                )
                status({
                    "run": run_id,
                    "status": "running",
                    "gen": step,
                    "total": total_steps,
                    "best": score,
                    "deps": bce,
                    "rmsd": err,
                    "pmin": score,
                    "pmax": score,
                    "kind": "xor",
                    "hist_row": [
                        step, score, bce, err, score, score,
                        last_metrics["q00"], last_metrics["q10"], last_metrics["q01"], last_metrics["q11"],
                    ],
                    "notes": f"xor {run_id}",
                })

                should_save = (
                    (step == 1)
                    or (step % max(1, int(save_every)) == 0)
                    or (step == total_steps)
                    or (score > best_score)
                    or (score == best_score and bce < best_bce)
                )
                if should_save:
                    path = os.path.join(save_dir, f"cnn_field_{run_id}_gen{step}_{score:.6f}.pt")
                    torch.save(
                        blob_from_model(model, {"metrics": last_metrics, "step": step, "run": run_id}),
                        path,
                    )
                    if score > best_score or (score == best_score and bce < best_bce):
                        best_score = score
                        best_bce = bce
                        best_path = path
    finally:
        status({"status": "done", "best": max(0.0, best_score), "notes": f"xor {run_id}"})

    print(f"Best acc {best_score:.4f}  bce {best_bce:.4f}  silent 0.500  OR 0.750  saved {best_path}")
    return best_path
