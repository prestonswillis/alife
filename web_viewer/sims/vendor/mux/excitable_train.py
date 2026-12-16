"""Train the input gains and a linear readout for the fixed excitable medium.

The medium itself is fixed (excitable.py). Learned parameters:
  * per-anode input offset and gain: amplitude = offset + gain * drive
  * a linear readout on the cathode trace, subsampled over the horizon

Objective: cross-entropy on the binned max(a, b). The decoder's
log2(bins) - CE is a lower bound on the information the cathode carries about
max(a, b), which is the same quantity excitable_task.py measures without
learning.

Modes select which anodes are driven, so the same code trains the
both-input model and the single-input controls:
  both : A and B driven            (the computation)
  a    : only A driven             (relay control)
  b    : only B driven             (relay control)

Two entry points:
  * `python3 excitable_train.py ...`  standalone run on the default 40x40 task layout
  * `train_job(...)`                  what `main.py --train` runs, on the viewer's layout,
                                      writing job status and viewer-loadable checkpoints

Nothing here runs automatically on import.
"""

import argparse
import hashlib
import math
import os
import time
import uuid

import torch
from torch.utils.checkpoint import checkpoint

from . import excitable as ex
from . import excitable_task as et

HORIZON = et.HORIZON
STIM_TICKS = et.STIM_TICKS
SUBSAMPLE = 1
N_BINS = int(round(2 * et.DRIVE_RANGE / et.MAX_BIN_WIDTH))
HELDOUT_N = 200
HELDOUT_SEED = 20241202
CHECKPOINT_DIR = os.path.join("data", "excitable")
MODES = ("both", "a", "b")


def default_layout():
    """The 40x40 layout excitable_task.py measures on. Points are (y, x)."""
    return {
        "size": et.SIZE,
        "anodes": [tuple(et.ANODE_A), tuple(et.ANODE_B)],
        "cathode": tuple(et.CATHODE),
        "radius": et.STIM_RADIUS,
    }


def _normalise_layout(layout):
    out = dict(layout) if layout else default_layout()
    out["size"] = int(out["size"])
    out["anodes"] = [tuple(int(v) for v in p) for p in out["anodes"]]
    out["cathode"] = tuple(int(v) for v in out["cathode"])
    out["radius"] = int(out.get("radius", et.STIM_RADIUS))
    return out


def _labels(pairs):
    return torch.tensor([et.max_bin(max(a, b)) for a, b in pairs], dtype=torch.long)


def bin_center(k):
    """Centre value of max(a, b) bin k."""
    return -et.DRIVE_RANGE + (int(k) + 0.5) * et.MAX_BIN_WIDTH


def _tick(u, v, stimulus):
    return ex.step(u, v, stimulus)


class ExcitableReadout(torch.nn.Module):
    """Learned input gains and readout around the fixed medium."""

    def __init__(self, mode="both", layout=None, horizon=None, stim_ticks=None,
                 subsample=SUBSAMPLE, init_offset=None, init_gain=None):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.layout = _normalise_layout(layout)
        self.horizon = int(HORIZON if horizon is None else horizon)
        self.stim_ticks = int(STIM_TICKS if stim_ticks is None else stim_ticks)
        self.subsample = int(subsample)
        offset = et.OFF if init_offset is None else float(init_offset)
        gain = et.GAIN if init_gain is None else float(init_gain)
        self.offset = torch.nn.Parameter(torch.tensor([offset, offset], dtype=torch.float32))
        self.gain = torch.nn.Parameter(torch.tensor([gain, gain], dtype=torch.float32))
        n_feat = len(range(0, self.horizon, self.subsample))
        self.readout = torch.nn.Linear(n_feat, N_BINS)
        size = self.layout["size"]
        radius = self.layout["radius"]
        self.register_buffer("mask_a", ex.point_stimulus(size, 1.0, self.layout["anodes"][0], radius=radius))
        self.register_buffer("mask_b", ex.point_stimulus(size, 1.0, self.layout["anodes"][1], radius=radius))
        self._weights_loaded = False

    def spec(self):
        """Everything needed to rebuild this model's structure from a checkpoint."""
        return {
            "mode": self.mode,
            "layout": dict(self.layout),
            "horizon": self.horizon,
            "stim_ticks": self.stim_ticks,
            "subsample": self.subsample,
        }

    def cathode_trace(self, a, b):
        """Cathode u over the horizon for a batch of drives. Returns (B, horizon)."""
        size = self.layout["size"]
        cy, cx = self.layout["cathode"]
        batch = a.shape[0]
        u0, v0 = ex.rest_field(size)
        u = u0.expand(batch, size, size).clone()
        v = v0.expand(batch, size, size).clone()

        stim = torch.zeros(batch, size, size, dtype=torch.float32)
        if self.mode in ("both", "a"):
            amp_a = self.offset[0] + self.gain[0] * a
            stim = stim + amp_a[:, None, None] * self.mask_a
        if self.mode in ("both", "b"):
            amp_b = self.offset[1] + self.gain[1] * b
            stim = stim + amp_b[:, None, None] * self.mask_b
        zero = torch.zeros_like(stim)

        trace = []
        for t in range(self.horizon):
            s = stim if t < self.stim_ticks else zero
            # Checkpoint each tick: recomputes the medium on backward instead of storing it.
            u, v = checkpoint(_tick, u, v, s, use_reentrant=False)
            trace.append(u[:, cy, cx])
        return torch.stack(trace, dim=1)

    def forward(self, a, b):
        features = self.cathode_trace(a, b)[:, ::self.subsample]
        return self.readout(features)


# ---------------------------------------------------------------- checkpoints

def gene_code(blob):
    """Short id of the learned parameters, shown in the viewer's generation list."""
    digest = hashlib.sha1()
    for key in ("offset", "gain", "readout.weight", "readout.bias"):
        digest.update(key.encode())
        digest.update(blob[key].detach().cpu().contiguous().numpy().tobytes())
    return "X-" + digest.hexdigest()[:6].upper()


def blob_from_model(model, extra=None):
    """Flat, viewer-loadable checkpoint dict for a model."""
    blob = {
        "_excitable": True,
        "spec": model.spec(),
        "offset": model.offset.detach().cpu().clone(),
        "gain": model.gain.detach().cpu().clone(),
        "readout.weight": model.readout.weight.detach().cpu().clone(),
        "readout.bias": model.readout.bias.detach().cpu().clone(),
    }
    blob["gene_code"] = gene_code(blob)
    if extra:
        blob.update(extra)
    return blob


def model_from_blob(blob):
    """Rebuild a model from `blob_from_model`. The result is in eval mode."""
    spec = blob["spec"]
    model = ExcitableReadout(
        spec["mode"], layout=spec["layout"], horizon=spec["horizon"],
        stim_ticks=spec["stim_ticks"], subsample=spec["subsample"],
    )
    with torch.no_grad():
        model.offset.copy_(blob["offset"].detach().cpu())
        model.gain.copy_(blob["gain"].detach().cpu())
        model.readout.weight.copy_(blob["readout.weight"].detach().cpu())
        model.readout.bias.copy_(blob["readout.bias"].detach().cpu())
    model.eval()
    model._weights_loaded = True
    return model


def with_layout(model, layout):
    """The same learned parameters on a different layout (for transfer checks)."""
    other = ExcitableReadout(
        model.mode, layout=layout, horizon=model.horizon,
        stim_ticks=model.stim_ticks, subsample=model.subsample,
    )
    with torch.no_grad():
        other.offset.copy_(model.offset.detach())
        other.gain.copy_(model.gain.detach())
        other.readout.weight.copy_(model.readout.weight.detach())
        other.readout.bias.copy_(model.readout.bias.detach())
    other.eval()
    return other


def compatible(model, other):
    """True when `other`'s readout can warm-start `model` (same feature layout)."""
    return (
        model.mode == other.mode
        and model.horizon == other.horizon
        and model.subsample == other.subsample
        and model.readout.weight.shape == other.readout.weight.shape
    )


# ------------------------------------------------------------------ evaluation

def _batch(n, generator):
    a = (torch.rand(n, generator=generator) * 2 - 1) * et.DRIVE_RANGE
    b = (torch.rand(n, generator=generator) * 2 - 1) * et.DRIVE_RANGE
    return a, b


@torch.no_grad()
def evaluate(model, n=HELDOUT_N, seed=HELDOUT_SEED):
    """Held-out accuracy, decoder information (bits), and the majority-class baseline."""
    was_training = model.training
    model.eval()
    pairs = et.sample_pairs(n, seed)
    a = torch.tensor([p[0] for p in pairs], dtype=torch.float32)
    b = torch.tensor([p[1] for p in pairs], dtype=torch.float32)
    labels = _labels(pairs)
    logits = model(a, b)
    ce = torch.nn.functional.cross_entropy(logits, labels).item()
    acc = (logits.argmax(dim=1) == labels).float().mean().item()
    counts = torch.bincount(labels, minlength=N_BINS).float()
    majority = (counts.max() / counts.sum()).item()
    info_bits = math.log2(N_BINS) - ce / math.log(2)
    model.train(was_training)
    return {"acc": acc, "majority": majority, "ce": ce, "info_bits": info_bits}


def info_score(metrics):
    """Decoder information as a fraction of the bin entropy, clipped to [0, 1]."""
    return max(0.0, min(1.0, metrics["info_bits"] / math.log2(N_BINS)))


@torch.no_grad()
def decode_max(model, a, b):
    """The model's estimate of max(a, b) for a drive pair. Returns (value, bin)."""
    was_training = model.training
    model.eval()
    logits = model(torch.tensor([float(a)]), torch.tensor([float(b)]))
    model.train(was_training)
    k = int(logits.argmax(dim=1).item())
    return bin_center(k), k


# -------------------------------------------------------------------- training

def train_job(layout, steps=200, batch=32, lr=1e-2, horizon=240, stim_ticks=None,
              init_gain=None, init_offset=0.0, heldout_n=64, transfer_layouts=(),
              seed_model=None, status_writer=None, save_dir="data", run_id=None,
              mode="both", transfer_every=10):
    """Train on the viewer's layout and report like a viewer job.

    Writes one checkpoint per step, named so the viewer's generation list finds
    them (`cnn_field_<run>_gen<step>_<score>.pt`), and reports progress through
    `status_writer` (main.write_job_status). Returns the best checkpoint's path.
    """
    status = status_writer or (lambda update, path=None: None)
    run_id = run_id or uuid.uuid4().hex[:4]
    torch.manual_seed(int(run_id, 16) if all(c in "0123456789abcdef" for c in run_id) else 0)
    generator = torch.Generator().manual_seed(int(time.time()) % (2 ** 31))

    stim_ticks = int(horizon if stim_ticks is None else stim_ticks)
    model = ExcitableReadout(
        mode, layout=layout, horizon=horizon, stim_ticks=stim_ticks,
        init_offset=init_offset, init_gain=init_gain,
    )
    warm = ""
    if seed_model is not None and compatible(model, seed_model):
        with torch.no_grad():
            model.offset.copy_(seed_model.offset.detach())
            model.gain.copy_(seed_model.gain.detach())
            model.readout.weight.copy_(seed_model.readout.weight.detach())
            model.readout.bias.copy_(seed_model.readout.bias.detach())
        warm = "  (warm-started)"
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr))
    transfer = [(lay, with_layout(model, lay)) for lay in transfer_layouts]

    start = evaluate(model, n=heldout_n)
    print(
        f"Excitable training {run_id}: world={model.layout['size']} horizon={horizon} steps={steps} "
        f"target=max(a,b)  loss=cross-entropy on {N_BINS} bins, batch {batch}, lr {lr:g}{warm}"
    )
    print(
        f"Held-out test: {heldout_n} fixed random pairs (seed {HELDOUT_SEED}). "
        f"Majority-class accuracy {start['majority']:.3f}; chance info 0.000 bits."
    )
    status({"run": run_id, "status": "running", "gen": 0, "total": steps,
            "notes": f"target max(a,b), excitable, horizon {horizon}"})

    best_score = -1.0
    best_path = None
    t0 = time.time()
    try:
        for step in range(1, steps + 1):
            a, b = _batch(batch, generator)
            labels = _labels(list(zip(a.tolist(), b.tolist())))
            loss = torch.nn.functional.cross_entropy(model(a, b), labels)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            metrics = evaluate(model, n=heldout_n)
            score = info_score(metrics)
            err = 1.0 - metrics["acc"]
            print(
                f"Step {step}/{steps}  loss={loss.item():.3f}  held-out score={score:.4f}  "
                f"info={metrics['info_bits']:.3f} bits  acc={metrics['acc']:.3f}  "
                f"majority={metrics['majority']:.3f}  gain={[round(g, 2) for g in model.gain.tolist()]}  "
                f"offset={[round(o, 2) for o in model.offset.tolist()]}  "
                f"{(time.time() - t0) / step:.2f}s/step"
            )
            if transfer and (step % transfer_every == 0 or step == steps):
                for lay, other in transfer:
                    with torch.no_grad():
                        other.offset.copy_(model.offset.detach())
                        other.gain.copy_(model.gain.detach())
                        other.readout.weight.copy_(model.readout.weight.detach())
                        other.readout.bias.copy_(model.readout.bias.detach())
                    tm = evaluate(other, n=heldout_n)
                    print(
                        f"  transfer gap={lay.get('gap', '?')}: info={tm['info_bits']:.3f} bits  "
                        f"acc={tm['acc']:.3f}  (trained gap={layout.get('gap', '?')})"
                    )
            status({
                "run": run_id, "status": "running", "gen": step, "total": steps,
                "best": score, "deps": metrics["ce"], "rmsd": err,
                "pmin": score, "pmax": score,
                "hist_row": [step, score, metrics["ce"], err, score, score],
                "notes": f"excitable {run_id}",
            })

            os.makedirs(save_dir, exist_ok=True)
            path = os.path.join(save_dir, f"cnn_field_{run_id}_gen{step}_{score:.6f}.pt")
            torch.save(blob_from_model(model, {"metrics": metrics, "step": step, "run": run_id}), path)
            if score > best_score:
                best_score = score
                best_path = path
    finally:
        status({"status": "done", "best": best_score, "notes": f"excitable {run_id}"})
    print(f"Best score {best_score:.4f}  majority acc {start['majority']:.3f}  saved {best_path}")
    return best_path


def train(mode="both", steps=300, batch=32, lr=1e-2, seed=0, eval_every=50, out_dir=CHECKPOINT_DIR):
    """Standalone run on the default task layout."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = ExcitableReadout(mode)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    print(f"mode={mode} steps={steps} batch={batch} lr={lr} seed={seed} horizon={model.horizon}")
    start = evaluate(model)
    print(f"step 0  held-out acc={start['acc']:.3f} majority={start['majority']:.3f} "
          f"info={start['info_bits']:.3f} bits")

    t0 = time.time()
    last = start
    for step in range(1, steps + 1):
        a, b = _batch(batch, generator)
        labels = _labels(list(zip(a.tolist(), b.tolist())))
        loss = torch.nn.functional.cross_entropy(model(a, b), labels)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 10 == 0:
            print(f"step {step}  loss={loss.item():.3f}  {(time.time() - t0) / step:.2f}s/step")
        if step % eval_every == 0 or step == steps:
            last = evaluate(model)
            print(f"step {step}  held-out acc={last['acc']:.3f} majority={last['majority']:.3f} "
                  f"info={last['info_bits']:.3f} bits  offset={model.offset.tolist()} "
                  f"gain={model.gain.tolist()}")

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"excitable_{mode}_s{seed}_n{steps}.pt")
    torch.save(blob_from_model(model, {
        "metrics": last, "start_metrics": start,
        "config": {"steps": steps, "batch": batch, "lr": lr, "seed": seed},
    }), path)
    print(f"saved {path}")
    return path, last


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=MODES, default="both")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--out-dir", default=CHECKPOINT_DIR)
    args = parser.parse_args()
    train(args.mode, args.steps, args.batch, args.lr, args.seed, args.eval_every, args.out_dir)


if __name__ == "__main__":
    main()
