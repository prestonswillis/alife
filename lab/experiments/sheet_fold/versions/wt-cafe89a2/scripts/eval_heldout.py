"""Held-out evaluation of a folding checkpoint: fresh starting sheets (seed 777, never used in training).

    python3 code/scripts/eval_heldout.py CKPT --out data/eval_<run>_gen<N>_heldout.json [--n 256]

Conditions: held-out (training noise, the trained tick count), rough start (3x the noise), long run (2x the
ticks: does the cylinder hold?). Success = shape error (Kabsch RMSD / radius) < 0.1 and seam gap < 1.5 spacings.
Stretch: how far the sheet's links pull apart on the way (link length / rest length; 1 = unstretched): per start,
the worst tick's 99th-percentile link, and the largest link at the end."""
import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sheet_fold.model import FoldNCA, flat_sheet, links, measure, measure_scan, rollout, scan_target  # noqa: E402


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
a = ap.parse_args()
b = torch.load(a.ckpt, map_location="cpu", weights_only=False)
cfg = b["cfg"]
lat = cfg.get("lattice", "square")
nca = FoldNCA(int(cfg["hidden"]), int(cfg["mlp"]), cfg["sense"], float(cfg["fire"]), float(cfg["max_move"]), lattice=lat,
              hold=cfg.get("hold", "none"))
nca.load_state_dict(b["state_dict"])
nca.eval()
w, l, t = int(cfg["width"]), int(cfg["length"]), int(cfg["eval_ticks"])
out = {"checkpoint": os.path.abspath(a.ckpt), "n": a.n, "seed": 777, "sense": cfg["sense"], "lattice": lat, "hold": cfg.get("hold", "none"),
       "target": cfg.get("target", "cylinder"),
       "conditions": {}}
for name, noise, ticks in (("held-out", 1, t), ("rough start", 3, t), ("long run", 1, 2 * t)):
    x0 = flat_sheet(a.n, w, l, float(cfg["noise"]) * noise, torch.Generator().manual_seed(777), lat)
    with torch.no_grad():
        x, _, xs = rollout(nca, x0, ticks, torch.Generator().manual_seed(778), keep=True)
    scan = cfg.get("target", "cylinder") != "cylinder"
    m = measure_scan(x, scan_target(cfg["target"], w, l, lat)) if scan else measure(x, w, l, lat)
    peak = torch.stack([links(s, lat).quantile(0.99, dim=1) for s in xs]).max(0).values  # (n,) worst tick
    end = links(x, lat).max(1).values
    k = int(m["success"].sum())
    out["conditions"][name] = {"cases": wilson(k, a.n), "successes": k, "ticks": ticks, "noise": float(cfg["noise"]) * noise,
                               "rmsd": [float(m["rmsd"].mean()), float(m["rmsd"].std())],
                               "rmsd_median": float(m["rmsd"].median()),
                               "seam": [float(m["seam"].mean()), float(m["seam"].std())],
                               "stretch_peak": [float(peak.mean()), float(peak.std())],
                               "stretch_end": [float(end.mean()), float(end.std())]}
    if scan:  # rmsd is the fit error (in the scan's size), seam the mean scan-to-sheet distance (spacings)
        out["conditions"][name]["coverage"] = [float(m["coverage"].mean()), float(m["coverage"].std())]
        out["conditions"][name]["fit"] = [float(v) for v in m["rmsd"]]
    print(name, json.dumps(out["conditions"][name]), flush=True)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(out, open(a.out, "w"), indent=1)
