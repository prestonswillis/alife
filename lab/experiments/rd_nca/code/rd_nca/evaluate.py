"""Held-out evaluation: 1,024 fresh episodes (spot bank seed 777, episode seed 777) for a trained NCA and the
references (the medium alone, the untrained NCA, an oracle told the disc).

    python3 -m rd_nca.evaluate data/rdnca_<run>_gen<N>_<s>.pt [--n 1024] [--out data/eval_rdnca_<run>.json]
"""

from __future__ import annotations

import argparse
import json
import os

import torch

from .model import NCA, GrayScott, disc_mask, score, wilson
from .train import DATA, bank, device, episodes


class Oracle(torch.nn.Module):
    """Told the disc: raise k outside it, leave the medium alone inside."""

    hidden = 1
    max_dk = 0.02

    def __init__(self, centers, size, radius):
        super().__init__()
        self.outside = 1 - disc_mask(centers, size, radius)

    def forward(self, u, v, beacon, h):
        return h, torch.zeros_like(u), self.max_dk * self.outside


@torch.no_grad()
def run(ctrl_fn, medium, u, v, centers, cfg, base_density, chunk=64):
    from .model import rollout
    res = {"success": [], "inside": [], "outside": []}
    for i in range(0, u.shape[0], chunk):
        sl = slice(i, i + chunk)
        ctrl = ctrl_fn(centers[sl])
        out = rollout(ctrl, medium, u[sl], v[sl], centers[sl], cfg["t"])
        s = score(out["v"], disc_mask(centers[sl], cfg["size"], cfg["radius"]), base_density)
        for k in res:
            res[k].append(s[k].cpu())
    return {k: torch.cat(x) for k, x in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = device()
    blob = torch.load(args.ckpt, map_location=dev, weights_only=False)
    cfg = blob["cfg"]
    medium = GrayScott().to(dev)
    u_ho, v_ho = bank(medium, 64, cfg["size"], 777, dev)
    base_density = float(blob["base_density"])
    u, v, centers = episodes(u_ho, v_ho, args.n, cfg["size"], torch.Generator().manual_seed(777), dev)

    trained = NCA(hidden=cfg["hidden"], h_clip=cfg.get("h_clip")).to(dev)
    trained.load_state_dict(blob["state_dict"])
    torch.manual_seed(int(blob["run"], 16))
    untrained = NCA(hidden=cfg["hidden"], h_clip=cfg.get("h_clip")).to(dev)
    arms = {
        "trained NCA": lambda c: trained,
        "medium alone": lambda c: None,
        "untrained NCA": lambda c: untrained,
        "oracle told the disc": lambda c: Oracle(c, cfg["size"], cfg["radius"]).to(dev),
    }
    out = {"ckpt": os.path.basename(args.ckpt), "n": args.n, "seed": 777, "arms": {}}
    for name, fn in arms.items():
        r = run(fn, medium, u, v, centers, cfg, base_density)
        k = float(r["success"].sum())
        p, lo, hi = wilson(k, args.n)
        out["arms"][name] = {"success": [p, lo, hi], "inside": float(r["inside"].mean()),
                             "outside": float(r["outside"].mean())}
        print(f"{name:22s} success {p:.3f} [{lo:.3f}, {hi:.3f}]  inside {float(r['inside'].mean()):.2f}  "
              f"outside {float(r['outside'].mean()):.4f}", flush=True)
    path = args.out or os.path.join(DATA, f"eval_{blob['run']}_gen{blob['step']}_heldout.json")
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
