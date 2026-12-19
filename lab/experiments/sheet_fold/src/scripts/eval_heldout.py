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
if int(cfg.get("grow", 0)) == 2:  # the fixed sheet, growing (sheet_fold.growsheet)
    from sheet_fold import growsheet as gs
    nca = FoldNCA(int(cfg["hidden"]), int(cfg["mlp"]), cfg["sense"], float(cfg["fire"]), float(cfg["max_move"]),
                  lattice=cfg.get("lattice", "square"), hold=cfg.get("hold", "none"))
    nca.load_state_dict(b["state_dict"])
    nca.eval()
    t = int(cfg["eval_ticks"])
    out = {"checkpoint": os.path.abspath(a.ckpt), "n": a.n, "seed": 777, "grow": 2, "conditions": {}}
    for name, noise, ticks in (("held-out", 1, t), ("rough start", 3, t), ("long run", 1, 2 * t)):
        sheets = gs.start(cfg, a.n, float(cfg["noise"]) * noise, 777)
        with torch.no_grad():
            gs.rollout(nca, sheets, ticks, float(cfg["split_len"]), torch.Generator().manual_seed(778))
        m = gs.measure(cfg, sheets)
        k = int(m["success"].sum())
        out["conditions"][name] = {"cases": wilson(k, a.n), "successes": k, "ticks": ticks,
                                   "noise": float(cfg["noise"]) * noise,
                                   "rmsd": [float(m["rmsd"].mean()), float(m["rmsd"].std())],
                                   "rmsd_median": float(m["rmsd"].median()),
                                   "seam": [float(m["seam"].mean()), float(m["seam"].std())],
                                   "size": [float(m["size"].mean()), float(m["size"].std())],
                                   "fit": [float(v) for v in m["rmsd"]]}
        print(name, json.dumps({k2: v for k2, v in out["conditions"][name].items() if k2 != "fit"}), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    sys.exit(0)
if int(cfg.get("grow", 0)):  # the growing sheet: its own rollout and measure (sheet_fold.grow)
    from sheet_fold import grow, meshsheet
    g3 = int(cfg["grow"]) == 3
    grow = meshsheet if g3 else grow
    nca = grow.make_nca(cfg)
    nca.load_state_dict(b["state_dict"])
    nca.eval()
    pts = grow.tube_points(int(cfg.get("tube_points", 2048)))
    t = int(cfg["eval_ticks"])
    out = {"checkpoint": os.path.abspath(a.ckpt), "n": a.n, "seed": 777, "grow": int(cfg["grow"]), "conditions": {}}
    for name, noise, ticks in (("held-out", 1, t), ("rough start", 3, t), ("long run", 1, 2 * t)):
        s = grow.start(cfg, a.n, float(cfg["noise"]) * noise, 777)
        with torch.no_grad():
            grow.rollout(nca, s, ticks, torch.Generator().manual_seed(778))
        m = grow.measure(s, pts)
        k = int(m["success"].sum())
        out["conditions"][name] = {"cases": wilson(k, a.n), "successes": k, "ticks": ticks,
                                   "noise": float(cfg["noise"]) * noise,
                                   "rmsd": [float(m["rmsd"].mean()), float(m["rmsd"].std())],
                                   "rmsd_median": float(m["rmsd"].median()),
                                   "seam": ([float(m["seam"].mean()), float(m["seam"].std())] if g3 else
                                            [float(1 - m["coverage"].mean()), float(m["coverage"].std())]),
                                   "coverage": [float(m["coverage"].mean()), float(m["coverage"].std())],
                                   "faces": [float(m["faces"].mean()), float(m["faces"].std())],
                                   "longest": [float(m["longest"].mean()), float(m["longest"].std())],
                                   "fit": [float(v) for v in m["rmsd"]]}
        print(name, json.dumps({k2: v for k2, v in out["conditions"][name].items() if k2 != "fit"}), flush=True)
    if g3 and cfg.get("score", "pair") in ("plane", "surface"):  # healing: every sheet has a corner torn off halfway
        s = grow.start(cfg, a.n, float(cfg["noise"]), 777)
        g, tg = torch.Generator().manual_seed(778), torch.Generator().manual_seed(779)
        with torch.no_grad():
            for tk in range(1, t + 1):
                nca.tick(s, g)
                if tk == t // 2:
                    for i in range(a.n):
                        grow.tear(s, i, tg, int(cfg["tear_min"]), int(cfg["tear_max"]))
        m = grow.measure(s, pts)
        k = int(m["success"].sum())
        out["conditions"]["torn corner"] = {"cases": wilson(k, a.n), "successes": k, "ticks": t, "tear_at": t // 2,
                                            "rmsd": [float(m["rmsd"].mean()), float(m["rmsd"].std())],
                                            "rmsd_median": float(m["rmsd"].median()),
                                            "seam": [float(m["coverage"].mean()), float(m["coverage"].std())],
                                            "coverage": [float(m["coverage"].mean()), float(m["coverage"].std())],
                                            "faces": [float(m["faces"].mean()), float(m["faces"].std())],
                                            "longest": [float(m["longest"].mean()), float(m["longest"].std())],
                                            "fit": [float(v) for v in m["rmsd"]]}
        print("torn corner", json.dumps({k2: v for k2, v in out["conditions"]["torn corner"].items() if k2 != "fit"}),
              flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    sys.exit(0)
lat = cfg.get("lattice", "square")
nca = FoldNCA(int(cfg["hidden"]), int(cfg["mlp"]), cfg["sense"], float(cfg["fire"]), float(cfg["max_move"]), lattice=lat,
              hold=cfg.get("hold", "none"))
nca.load_state_dict(b["state_dict"])
nca.eval()
w, l, t = int(cfg["width"]), int(cfg["length"]), int(cfg["eval_ticks"])
out = {"checkpoint": os.path.abspath(a.ckpt), "n": a.n, "seed": 777, "sense": cfg["sense"], "lattice": lat, "hold": cfg.get("hold", "none"),
       "target": cfg.get("target", "cylinder"),
       "conditions": {}}
scan = cfg.get("target", "cylinder") != "cylinder"
pts = scan_target(cfg["target"], w, l, lat, n=int(cfg.get("scan_points", 1536))) if scan else None
chunk = max(1, min(a.n, int(4e6 // (w * l))))  # starts rolled out at a time, so a big sheet fits in memory
for name, noise, ticks in (("held-out", 1, t), ("rough start", 3, t), ("long run", 1, 2 * t)):
    x0 = flat_sheet(a.n, w, l, float(cfg["noise"]) * noise, torch.Generator().manual_seed(777), lat)
    gen = torch.Generator().manual_seed(778)
    xs_end, peaks = [], []
    with torch.no_grad():
        for k in range(0, a.n, chunk):  # (one chunk = every start when the sheet is small: as before)
            x, h = x0[k:k + chunk], torch.zeros(x0[k:k + chunk].shape[:-1] + (nca.hidden,))
            peak = links(x, lat).quantile(0.99, dim=1)
            for _ in range(ticks):
                x, h = nca(x, h, gen)
                peak = torch.maximum(peak, links(x, lat).quantile(0.99, dim=1))
            xs_end.append(x)
            peaks.append(peak)
    x, peak = torch.cat(xs_end), torch.cat(peaks)  # peak: per start, the worst tick
    m = measure_scan(x, pts) if scan else measure(x, w, l, lat)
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
