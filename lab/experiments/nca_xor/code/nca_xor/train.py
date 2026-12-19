"""Train the medium-free NCA to compute XOR at P with A, B, P placed at random.

    python3 -m nca_xor.train --run-id 1a2b --steps 2000 [--status data/jobs/<job>.json]

Checkpoints: data/ncaxor_<run>_gen<N>_<cases>.pt. With --status, writes a job file the viewer reads
(hist rows: step, cases, loss, layouts, q00, q01, q10, q11).
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from .model import NCA, balanced_bce, episodes, fixed_layout, layouts, rollout

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def write_status(path, update):
    if not path:
        return
    data = {}
    if os.path.isfile(path):
        try:
            data = json.load(open(path))
        except (OSError, ValueError):
            data = {}
    update = dict(update)
    row = update.pop("hist_row", None)
    data.update(update)
    if row is not None:
        data["hist"] = list(data.get("hist") or []) + [row]
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate(nca, lay, cfg, dev, chunk: int = 64):
    """cases, layouts solved and per-case accuracy over every layout x 4 cases."""
    right, case_idx = [], []
    for i in range(0, lay.shape[0], chunk):
        inp, tgt, _, ci = episodes(lay[i:i + chunk], cfg["size"], dev)
        out = rollout(nca, inp, inp[:, 2:3], cfg["t"])
        right.append(((out["logit"] > 0).float() == tgt).float().cpu())
        case_idx.append(ci.cpu())
    right, case_idx = torch.cat(right), torch.cat(case_idx)
    per = right.view(-1, 4)
    return {"cases": float(right.mean()), "layouts": float((per.sum(1) == 4).float().mean()),
            **{f"q{c}": float(per[:, j].mean()) for j, c in enumerate(["00", "01", "10", "11"])}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--layouts", type=int, default=8, help="layouts per batch (x 4 cases)")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--t", type=int, default=96, help="NCA steps per episode")
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--heldout-n", type=int, default=32, help="training held-out layouts (x 4 cases)")
    ap.add_argument("--fixed-frac", type=float, default=0.0,
                    help="curriculum: train on the fixed layout for this fraction of steps, then random (resistive: 0.5)")
    ap.add_argument("--init-std", type=float, default=0.0, help="last layer's starting spread (0 = all zeros)")
    ap.add_argument("--status", default=None)
    args = ap.parse_args()
    cfg = {"size": args.size, "t": args.t, "hidden": args.hidden}

    seed = int(args.run_id, 16)
    torch.manual_seed(seed)
    dev = device()
    nca = NCA(hidden=args.hidden, init_std=args.init_std).to(dev)
    opt = torch.optim.Adam(nca.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(args.steps * 0.6), int(args.steps * 0.85)], 0.3)
    gen = torch.Generator().manual_seed(seed)
    ho = layouts(args.heldout_n, args.size, torch.Generator().manual_seed(4242))

    write_status(args.status, {"status": "running", "gen": 0, "total": args.steps, "pid": os.getpid(),
                               "settings": {**cfg, "layouts": args.layouts, "lr": args.lr, "steps": args.steps,
                                            "fixed_frac": args.fixed_frac, "init_std": args.init_std}})
    print(f"nca_xor {args.run_id}: grid {args.size}, {args.t} steps/episode, hidden {args.hidden}, "
          f"{args.layouts} layouts x 4 cases per batch, lr {args.lr}, curriculum fixed {args.fixed_frac:.0%} -> random, "
          f"last-layer init std {args.init_std}, device {dev}")
    best, best_path, t0 = -1.0, None, time.time()
    for step in range(0, args.steps + 1):
        if step > 0:
            fixed = (step - 1) / args.steps < args.fixed_frac  # same rule as the resistive curriculum
            lay = fixed_layout(1, args.size) if fixed else layouts(args.layouts, args.size, gen)
            inp, tgt, _, _ = episodes(lay, args.size, dev)
            out = rollout(nca, inp, inp[:, 2:3], args.t)
            loss = balanced_bce(out["logit"], tgt)
            opt.zero_grad()
            loss.backward()
            for p in nca.parameters():  # per-parameter gradient normalisation (Mordvintsev et al.)
                if p.grad is not None:
                    p.grad /= p.grad.norm() + 1e-8
            opt.step()
            sched.step()
        else:
            loss = torch.tensor(float("nan"))
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate(nca, ho, cfg, dev)
            dt = (time.time() - t0) / max(1, step)
            print(f"Step {step}/{args.steps} loss={float(loss):.4f} | held-out: cases={ev['cases']:.3f} "
                  f"layouts={ev['layouts']:.3f} (00={ev['q00']:.2f} 01={ev['q01']:.2f} 10={ev['q10']:.2f} "
                  f"11={ev['q11']:.2f})  {dt:.2f}s/step", flush=True)
            if step > 0 and ev["cases"] >= best:
                best = ev["cases"]
                best_path = os.path.join(DATA, f"ncaxor_{args.run_id}_gen{step}_{ev['cases']:.4f}.pt")
                torch.save({"_nca_xor": True, "state_dict": nca.state_dict(), "cfg": cfg, "step": step,
                            "metrics": ev, "run": args.run_id}, best_path)
            write_status(args.status, {"gen": step, "stage": "fixed" if (step - 1) / args.steps < args.fixed_frac else "random", "best": max(best, 0.0), "best_path": best_path,
                                       "hist_row": [step, ev["cases"], float(loss), ev["layouts"],
                                                    ev["q00"], ev["q01"], ev["q10"], ev["q11"]]})
    write_status(args.status, {"status": "done", "gen": args.steps, "best": best, "best_path": best_path})
    print(f"Best: cases {best:.3f} saved {best_path}")


if __name__ == "__main__":
    main()
