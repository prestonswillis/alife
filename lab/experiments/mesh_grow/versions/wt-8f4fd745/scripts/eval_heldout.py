"""Held-out evaluation of a growing-mesh checkpoint: fresh starting prisms (seed 777, never used in training).

    python3 code/scripts/eval_heldout.py CKPT --out data/eval_<run>_gen<N>_grow.json [--n 256]

Conditions: held-out (training noise, the trained tick count), rough start (3x the noise), long run (2x the
ticks: does the shape hold?), stability (512 ticks, the fit measured every 64: does it settle or drift?). Shaped = fit error < 0.1 radii. Also: triangles at the end, and the longest edge
(the most a link is stretched; edges split at split_len while the mesh can still grow)."""
import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mesh_grow.model import measure, rollout  # noqa: E402
from mesh_grow.train import make_nca, start, target_of  # noqa: E402

try:  # code frozen before surface scoring scores cells only
    from mesh_grow.train import measure_of
except ImportError:
    def measure_of(cfg, b, pts, volume=False):
        return measure(b, pts)


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [p, max(0.0, c - h), min(1.0, c + h)]


ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=256)
ap.add_argument("--only", default="", help="comma-separated conditions to run (e.g. stability); merged into --out")
a = ap.parse_args()
b = torch.load(a.ckpt, map_location="cpu", weights_only=False)
cfg = b["cfg"]
nca = make_nca(cfg)
nca.load_state_dict(b["state_dict"])
nca.eval()
pts = target_of({"target_points": 2048, **cfg})
t = int(cfg["eval_ticks"])
out = {"checkpoint": os.path.abspath(a.ckpt), "n": a.n, "seed": 777, "grow": int(cfg["grow"]),
       "max_faces": int(cfg["max_faces"]),
       "target": cfg.get("target", "cylinder"), "score": cfg.get("score", "cells"), "conditions": {}}
only = {c.strip() for c in a.only.split(",") if c.strip()}
if only and os.path.exists(a.out):
    out["conditions"] = json.load(open(a.out)).get("conditions", {})
for name, noise, ticks in (("held-out", 1, t), ("rough start", 3, t), ("long run", 1, 2 * t), ("stability", 1, 512)):
    if only and name not in only:
        continue
    batch = start(cfg, a.n, float(cfg["noise"]) * noise, 777)
    gen, curve, done = torch.Generator().manual_seed(778), [], 0
    with torch.no_grad():
        while done < ticks:  # the stability run is measured every 64 ticks; the others only at the end
            step = min(64, ticks - done) if name == "stability" else ticks
            rollout(nca, batch, step, gen)
            done += step
            if name == "stability":
                mc = measure_of(cfg, batch, pts)
                curve.append([done, float(mc["rmsd"].mean()), int(mc["success"].sum()), float(mc["longest"].mean())])
    m = measure_of(cfg, batch, pts, volume=(name == "held-out"))
    k = int(m["success"].sum())
    out["conditions"][name] = {"cases": wilson(k, a.n), "successes": k, "ticks": ticks, "noise": float(cfg["noise"]) * noise,
                               "rmsd": [float(m["rmsd"].mean()), float(m["rmsd"].std())],
                               "rmsd_median": float(m["rmsd"].median()),
                               "faces": [float(m["faces"].mean()), float(m["faces"].std())],
                               "longest": [float(m["longest"].mean()), float(m["longest"].std())],
                               "fit": [float(v) for v in m["rmsd"]]}
    if curve:  # [tick, mean fit, shaped, mean longest edge]
        out["conditions"][name]["curve"] = curve
    for extra in ("p95", "iou", "cell_fit", "area"):  # surface scoring: worst parts, volume overlap, the cells-only fit
        if extra in m:
            out["conditions"][name][extra] = [float(m[extra].mean()), float(m[extra].std())]
            out["conditions"][name][extra + "_all"] = [float(v) for v in m[extra]]
    print(name, json.dumps({k2: v for k2, v in out["conditions"][name].items() if k2 != "fit" and not k2.endswith("_all")}),
          flush=True)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(out, open(a.out, "w"), indent=1)
