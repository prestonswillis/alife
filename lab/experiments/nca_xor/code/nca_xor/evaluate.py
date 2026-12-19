"""Held-out evaluation: 256 fresh layouts (seed 777, never used in training) x 4 cases = 1,024 episodes.

    python3 -m nca_xor.evaluate data/ncaxor_<run>_gen<N>_<cases>.pt [--out data/eval_<run>_gen<N>_heldout.json]

Arms: the trained NCA and the same architecture untrained. Reports cases, layouts solved, each case and
accuracy by the larger of the A-P and B-P distances.
"""

from __future__ import annotations

import argparse
import json
import os
import re

import torch

from .model import NCA, episodes, layouts, rollout, torus_dist, wilson
from .train import DATA, device

BINS = [(8, 16), (16, 24), (24, 32), (32, 46)]


@torch.no_grad()
def run_arm(nca, lay, cfg, dev, chunk=64):
    right, ci = [], []
    for i in range(0, lay.shape[0], chunk):
        inp, tgt, _, c = episodes(lay[i:i + chunk], cfg["size"], dev)
        out = rollout(nca, inp, inp[:, 2:3], cfg["t"])
        right.append(((out["logit"] > 0).float() == tgt).float().cpu())
        ci.append(c.cpu())
    right = torch.cat(right)
    per = right.view(-1, 4)
    n = right.numel()
    far = torch.maximum(torus_dist(lay[:, 0], lay[:, 2], cfg["size"]), torus_dist(lay[:, 1], lay[:, 2], cfg["size"]))
    far4 = far.repeat_interleave(4)
    by_dist = {}
    for lo, hi in BINS:
        m = (far4 >= lo) & (far4 < hi)
        if m.any():
            by_dist[f"{lo}-{hi}"] = [*wilson(float(right[m].sum()), int(m.sum())), int(m.sum())]
    return {"cases": list(wilson(float(right.sum()), n)),
            "layouts": list(wilson(float((per.sum(1) == 4).sum()), per.shape[0])),
            **{f"q{k}": list(wilson(float(per[:, j].sum()), per.shape[0])) for j, k in enumerate(["00", "01", "10", "11"])},
            "by_far_distance": by_dist}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--layouts", type=int, default=256)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = blob["cfg"]
    dev = device()
    lay = layouts(args.layouts, cfg["size"], torch.Generator().manual_seed(777))
    trained = NCA(hidden=cfg["hidden"]).to(dev)
    trained.load_state_dict(blob["state_dict"])
    torch.manual_seed(777)
    untrained = NCA(hidden=cfg["hidden"]).to(dev)
    with torch.no_grad():  # the zero-initialised last layer outputs nothing; give it random weights instead
        torch.nn.init.normal_(untrained.fc2.weight, std=0.05)
    arms = {"trained NCA": run_arm(trained.eval(), lay, cfg, dev), "untrained NCA": run_arm(untrained.eval(), lay, cfg, dev)}
    for name, a in arms.items():
        c, lo, hi = a["cases"]
        print(f"{name:16s} cases {c:.3f} [{lo:.3f}, {hi:.3f}]  layouts {a['layouts'][0]:.3f}  "
              + " ".join(f"{k}={a['q' + k][0]:.2f}" for k in ("00", "01", "10", "11")))
        print("                 by farther input–P distance: "
              + "  ".join(f"{k}: {v[0]:.3f} (n={v[3]})" for k, v in a["by_far_distance"].items()))
    m = re.search(r"ncaxor_([0-9a-f]{4})_gen(\d+)_", os.path.basename(args.ckpt))
    out = args.out or os.path.join(DATA, f"eval_{m.group(1)}_gen{m.group(2)}_heldout.json")
    json.dump({"ckpt": os.path.basename(args.ckpt), "n": 4 * args.layouts, "layout_seed": 777, "arms": arms},
              open(out, "w"), indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
