"""Train the NCA to keep Gray-Scott spots inside a disc around a beacon and clear them elsewhere.

    python3 -m rd_nca.train --run-id 1a2b --steps 600 [--status data/jobs/<job>.json] [--area <id>]

Writes checkpoints data/rdnca_<run>_gen<N>_<success>.pt and, with --status, a job file the viewer reads.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from .model import NCA, GrayScott, disc_mask, loss_fn, rollout, score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
BANK_DIR = os.path.join(DATA, "rd_nca")


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def bank(medium, n: int, size: int, seed: int, dev):
    """Spot patterns the medium formed on its own, cached on disk (seed 1 = training, 777 = held-out)."""
    os.makedirs(BANK_DIR, exist_ok=True)
    path = os.path.join(BANK_DIR, f"bank_{size}_{n}_{seed}.pt")
    if os.path.isfile(path):
        u, v = torch.load(path)
    else:
        u, v = medium.self_organize(n, size, seed=seed, device=dev)
        u, v = u.cpu(), v.cpu()
        torch.save((u, v), path)
    return u.to(dev), v.to(dev)


def episodes(u_bank, v_bank, n: int, size: int, gen: torch.Generator, dev):
    """n episodes: a bank pattern, randomly shifted and flipped, and a random beacon position."""
    idx = torch.randint(0, u_bank.shape[0], (n,), generator=gen)
    sh = torch.randint(0, size, (n, 2), generator=gen)
    flip = torch.rand(n, generator=gen) < 0.5
    us, vs = [], []
    for i in range(n):
        u, v = u_bank[idx[i]], v_bank[idx[i]]
        u = torch.roll(u, shifts=(int(sh[i, 0]), int(sh[i, 1])), dims=(-2, -1))
        v = torch.roll(v, shifts=(int(sh[i, 0]), int(sh[i, 1])), dims=(-2, -1))
        if flip[i]:
            u, v = u.flip(-1), v.flip(-1)
        us.append(u)
        vs.append(v)
    centers = torch.randint(0, size, (n, 2), generator=gen).to(dev)
    return torch.stack(us), torch.stack(vs), centers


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
def evaluate(nca, medium, u, v, centers, cfg, base_density, chunk: int = 32):
    succ, inside, outside = [], [], []
    for i in range(0, u.shape[0], chunk):
        out = rollout(nca, medium, u[i:i + chunk], v[i:i + chunk], centers[i:i + chunk], cfg["t"])
        s = score(out["v"], disc_mask(centers[i:i + chunk], cfg["size"], cfg["radius"]), base_density)
        succ.append(s["success"]); inside.append(s["inside"]); outside.append(s["outside"])
    return {"success": float(torch.cat(succ).mean()), "inside": float(torch.cat(inside).mean()),
            "outside": float(torch.cat(outside).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--t", type=int, default=192, help="medium steps per episode")
    ap.add_argument("--radius", type=float, default=14.0)
    ap.add_argument("--hidden", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--ctrl-weight", type=float, default=1.0)
    ap.add_argument("--h-clip", type=float, default=None, help="bound on the NCA's hidden state")
    ap.add_argument("--balanced", action="store_true", help="weight the disc and the rest equally in the loss")
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--heldout-n", type=int, default=64)
    ap.add_argument("--status", default=None)
    args = ap.parse_args()
    cfg = {"size": args.size, "t": args.t, "radius": args.radius, "hidden": args.hidden, "h_clip": args.h_clip,
           "balanced": bool(args.balanced)}

    seed = int(args.run_id, 16)
    torch.manual_seed(seed)
    dev = device()
    medium = GrayScott().to(dev)
    nca = NCA(hidden=args.hidden, h_clip=args.h_clip).to(dev)
    opt = torch.optim.Adam(nca.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(args.steps * 0.6), int(args.steps * 0.85)], 0.3)

    u_tr, v_tr = bank(medium, 128, args.size, 1, dev)
    u_ho, v_ho = bank(medium, 64, args.size, 777, dev)
    base_density = float((v_tr > 0.2).float().mean())
    base_v = float(v_tr.mean())
    gen = torch.Generator().manual_seed(seed)
    ho = episodes(u_ho, v_ho, args.heldout_n, args.size, torch.Generator().manual_seed(4242), dev)

    write_status(args.status, {"status": "running", "gen": 0, "total": args.steps, "pid": os.getpid(),
                               "settings": {**cfg, "batch": args.batch, "lr": args.lr, "steps": args.steps}})
    print(f"rd_nca {args.run_id}: grid {args.size}, {args.t} medium steps/episode, disc radius {args.radius}, "
          f"batch {args.batch}, lr {args.lr}, device {dev}; medium's own spot density {base_density:.3f}")
    start = evaluate(nca, medium, *ho, cfg, base_density)
    print(f"start: success {start['success']:.3f} inside {start['inside']:.2f} outside {start['outside']:.3f}")
    best, best_path = -1.0, None
    t0 = time.time()
    for step in range(1, args.steps + 1):
        u, v, centers = episodes(u_tr, v_tr, args.batch, args.size, gen, dev)
        out = rollout(nca, medium, u, v, centers, args.t)
        mask = disc_mask(centers, args.size, args.radius)
        loss = loss_fn(out["v_avg"], mask, base_v, balanced=args.balanced) + args.ctrl_weight * out["ctrl"] / (nca.max_dk ** 2) * 1e-3
        opt.zero_grad()
        loss.backward()
        for p in nca.parameters():  # per-parameter gradient normalisation (Mordvintsev et al.)
            if p.grad is not None:
                p.grad /= p.grad.norm() + 1e-8
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps or step == 1:
            ev = evaluate(nca, medium, *ho, cfg, base_density)
            dt = (time.time() - t0) / step
            print(f"Step {step}/{args.steps} loss={float(loss):.4f} | held-out: success={ev['success']:.3f} "
                  f"inside={ev['inside']:.2f} outside={ev['outside']:.3f}  {dt:.2f}s/step", flush=True)
            path = None
            if ev["success"] >= best:
                best = ev["success"]
                path = os.path.join(DATA, f"rdnca_{args.run_id}_gen{step}_{ev['success']:.4f}.pt")
                torch.save({"_rd_nca": True, "state_dict": nca.state_dict(), "cfg": cfg, "step": step,
                            "metrics": ev, "run": args.run_id, "base_density": base_density}, path)
                best_path = path
            write_status(args.status, {"gen": step, "best": best, "best_path": best_path,
                                       "hist_row": [step, ev["success"], float(loss), ev["outside"], ev["inside"]]})
    write_status(args.status, {"status": "done", "gen": args.steps, "best": best, "best_path": best_path})
    print(f"Best: success {best:.3f} saved {best_path}")


if __name__ == "__main__":
    main()
