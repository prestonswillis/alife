"""Train the folding NCA.

    python3 -m sheet_fold.train --run-id 1a2b --steps 1500 [--sense self] [--status data/jobs/<job>.json]

Checkpoints: data/fold_<run>_gen<N>_<score>.pt (best training held-out score so far). With --status, writes the job
file the viewer reads: hist rows [step, score, success, rmsd, seam, loss], score = mean of max(0, 1 - rmsd).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from .model import FoldNCA, chamfer_loss, cylinder, flat_sheet, measure, measure_scan, pair_loss, rollout, scan_target

DEFAULTS = dict(steps=1500, batch=8, width=24, length=16, hidden=16, mlp=128, sense="neighbours", lr=2e-3,
                ticks_min=40, ticks_max=64, noise=0.05, fire=0.5, max_move=0.6, eval_every=25, heldout_n=64,
                eval_ticks=56, lattice="square", hold="none", target="cylinder",
                scan_points=1536, grow=0, split_len=2.0, max_faces=512, tube_points=2048, seed_path="", sense_grad=0,
                score="pair", heal=0.0, score_from=0.5, orient_w=1.0, area_w=1.0, tear_min=2, tear_max=4, score_every=1, cover_margin=0.0, edge_w=0.0, fold_w=0.0, bptt=0)
# score="plane" (grow=3): no addresses; each triangle scored on lying on the tube facing the right way, plus coverage
# and total area, at every tick from score_from x ticks; heal: the chance a sheet has a corner torn off (tear_min to
# tear_max hops around a border cell) in the run's second quarter (sheet_fold.meshsheet). "pair": as before.
# sense_grad=1 (grow=3): cells also sense each hidden channel's gradient over their neighbours (meshsheet.MeshSheetNCA).
# seed_path: a checkpoint to continue from (its network's weights; growing sheets, grow=1 or 3, only). "": fresh.
# grow=2: the fixed sheet's own code, on a sheet that starts as 3 x 3 cells and inserts rows and columns where its
# links are longer than split_len, up to width x length (sheet_fold.growsheet).
# grow=1: the sheet grows instead, as the 3-D mesh does (sheet_fold.grow): a 3 x 3 triangle patch that splits edges
# longer than split_len, up to max_faces triangles, scored against the open tube. 0: the fixed sheet (as before).
# grow=3: the 3-D mesh's sensing and edge splitting on the triangle sheet's start patch, scored by pair_loss
# against the cylinder at each cell's address on the full sheet (sheet_fold.meshsheet).


def _grow_mod(cfg):
    from . import grow, meshsheet
    return meshsheet if int(cfg.get("grow", 0)) == 3 else grow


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
def evaluate(nca, cfg, x0, ticks, seed=0):
    x, _ = rollout(nca, x0, ticks, torch.Generator().manual_seed(seed))
    if cfg.get("target", "cylinder") != "cylinder":  # a scanned shape: rmsd is the fit error, success fit < 0.1
        m = measure_scan(x, scan_target(cfg["target"], cfg["width"], cfg["length"], cfg.get("lattice", "square"),
                                        n=int(cfg.get("scan_points", 1536))))
    else:
        m = measure(x, cfg["width"], cfg["length"], cfg.get("lattice", "square"))
    return {"score": float((1 - m["rmsd"]).clamp(min=0).mean()), "success": float(m["success"].mean()),
            "rmsd": float(m["rmsd"].mean()), "seam": float(m["seam"].mean())}


@torch.no_grad()
def evaluate_grow(nca, cfg, pts, n, ticks, seed=4242):
    grow = _grow_mod(cfg)
    s = grow.start(cfg, n, float(cfg["noise"]), seed)
    grow.rollout(nca, s, ticks, torch.Generator().manual_seed(seed + 1))
    m = grow.measure(s, pts)
    return {"score": float((1 - m["rmsd"]).clamp(min=0).mean()), "success": float(m["success"].mean()),
            "rmsd": float(m["rmsd"].mean()), "seam": float(m.get("seam", m["coverage"]).mean()), "faces": float(m["faces"].mean())}


def train_grow(run_id: str, status: str, data: str, cfg: dict):
    """The growing sheet (grow=1, sheet_fold.grow; grow=3, sheet_fold.meshsheet): the same training loop."""
    grow = _grow_mod(cfg)
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    seed = int(run_id, 16)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    nca = grow.make_nca(cfg)
    if cfg.get("seed_path"):  # continue from that run's weights
        st = torch.load(cfg["seed_path"], map_location="cpu", weights_only=False)["state_dict"]
        grow.load_seed(nca, st) if hasattr(grow, "load_seed") else nca.load_state_dict(st)
    if cfg.get("score", "pair") in ("plane", "surface"):
        nca.checkpoint = True  # long rollouts scored every tick: recompute the network in the backward pass
    opt = torch.optim.Adam(nca.parameters(), lr=cfg["lr"])
    steps = int(cfg["steps"])
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(steps * 0.6), int(steps * 0.85)], 0.3)
    pts = grow.tube_points(int(cfg["tube_points"]))
    os.makedirs(data, exist_ok=True)
    write_status(status, {"status": "running", "gen": 0, "total": steps, "pid": os.getpid(), "settings": cfg})
    print(f"sheet_fold {run_id}: growing sheet from a 3x3 triangle patch (edges over {cfg['split_len']} split, up to "
          f"{cfg['max_faces']} triangles), target {'the cylinder at each cell address' if int(cfg['grow']) == 3 else 'the open tube'}, hidden {cfg['hidden']}, mlp {cfg['mlp']}, batch "
          f"{cfg['batch']}, ticks {cfg['ticks_min']}-{cfg['ticks_max']}, noise {cfg['noise']}, lr {cfg['lr']}, "
          f"{steps} steps", flush=True)
    best, best_path, t0 = -1.0, None, time.time()
    for step in range(steps + 1):
        loss = float("nan")
        if step > 0:
            s = grow.start(cfg, int(cfg["batch"]), float(cfg["noise"]), int(torch.randint(0, 2 ** 31, (1,), generator=gen)))
            ticks = int(torch.randint(cfg["ticks_min"], cfg["ticks_max"] + 1, (1,), generator=gen))
            if hasattr(grow, "train_rollout"):
                lv = grow.train_rollout(nca, s, ticks, gen)
            else:
                grow.rollout(nca, s, ticks, gen)
                lv = grow.loss_fn(s, pts)
            opt.zero_grad()
            lv.backward()
            for p in nca.parameters():  # per-parameter gradient normalisation (Mordvintsev et al.)
                if p.grad is not None:
                    p.grad /= p.grad.norm() + 1e-8
            opt.step()
            sched.step()
            loss = float(lv)
        if step % cfg["eval_every"] == 0 or step == steps:
            ev = evaluate_grow(nca, cfg, pts, int(cfg["heldout_n"]) // 2, int(cfg["eval_ticks"]))
            print(f"Step {step}/{steps} loss={loss:.4f} | held-out: score={ev['score']:.3f} success={ev['success']:.3f} "
                  f"rmsd={ev['rmsd']:.3f} seam/coverage={ev['seam']:.2f} triangles={ev['faces']:.0f}  "
                  f"{(time.time() - t0) / max(1, step):.2f}s/step", flush=True)
            if step > 0 and ev["score"] >= best:
                best = ev["score"]
                best_path = os.path.abspath(os.path.join(data, f"fold_{run_id}_gen{step}_{ev['score']:.4f}.pt"))
                torch.save({"_sheet_fold": True, "state_dict": nca.state_dict(), "cfg": cfg, "step": step,
                            "metrics": ev, "run": run_id}, best_path)
            write_status(status, {"gen": step, "best": max(best, 0.0), "best_path": best_path,
                                  "hist_row": [step, ev["score"], ev["success"], ev["rmsd"], ev["seam"], loss]})
    write_status(status, {"status": "done", "gen": steps, "best": best, "best_path": best_path})
    print(f"Best: score {best:.3f} saved {best_path}", flush=True)
    return best_path


@torch.no_grad()
def evaluate_growsheet(nca, cfg, n, ticks, seed=4242):
    from . import growsheet as gs
    sheets = gs.start(cfg, n, float(cfg["noise"]), seed)
    gs.rollout(nca, sheets, ticks, float(cfg["split_len"]), torch.Generator().manual_seed(seed + 1))
    m = gs.measure(cfg, sheets)
    return {"score": float((1 - m["rmsd"]).clamp(min=0).mean()), "success": float(m["success"].mean()),
            "rmsd": float(m["rmsd"].mean()), "seam": float(m["seam"].mean()), "size": float(m["size"].mean())}


def train_growsheet(run_id: str, status: str, data: str, cfg: dict):
    """grow=2: the fixed sheet's training loop, on growing sheets."""
    from . import growsheet as gs
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    seed = int(run_id, 16)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    nca = FoldNCA(cfg["hidden"], cfg["mlp"], cfg["sense"], cfg["fire"], cfg["max_move"], lattice=cfg["lattice"],
                  hold=cfg["hold"])
    opt = torch.optim.Adam(nca.parameters(), lr=cfg["lr"])
    steps = int(cfg["steps"])
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(steps * 0.6), int(steps * 0.85)], 0.3)
    os.makedirs(data, exist_ok=True)
    write_status(status, {"status": "running", "gen": 0, "total": steps, "pid": os.getpid(), "settings": cfg})
    print(f"sheet_fold {run_id}: {cfg['lattice']} sheet growing from 3x3 to {cfg['width']}x{cfg['length']} (rows and "
          f"columns inserted where links pass {cfg['split_len']}), sense {cfg['sense']}, hidden {cfg['hidden']}, "
          f"mlp {cfg['mlp']}, batch {cfg['batch']}, ticks {cfg['ticks_min']}-{cfg['ticks_max']}, noise {cfg['noise']}, "
          f"lr {cfg['lr']}, {steps} steps", flush=True)
    best, best_path, t0 = -1.0, None, time.time()
    for step in range(steps + 1):
        loss = float("nan")
        if step > 0:
            sheets = gs.start(cfg, int(cfg["batch"]), float(cfg["noise"]), int(torch.randint(0, 2 ** 31, (1,), generator=gen)))
            ticks = int(torch.randint(cfg["ticks_min"], cfg["ticks_max"] + 1, (1,), generator=gen))
            gs.rollout(nca, sheets, ticks, float(cfg["split_len"]), gen)
            lv = gs.loss_fn(cfg, sheets)
            opt.zero_grad()
            lv.backward()
            for p in nca.parameters():  # per-parameter gradient normalisation (Mordvintsev et al.)
                if p.grad is not None:
                    p.grad /= p.grad.norm() + 1e-8
            opt.step()
            sched.step()
            loss = float(lv)
        if step % cfg["eval_every"] == 0 or step == steps:
            ev = evaluate_growsheet(nca, cfg, int(cfg["heldout_n"]), int(cfg["eval_ticks"]))
            print(f"Step {step}/{steps} loss={loss:.4f} | held-out: score={ev['score']:.3f} success={ev['success']:.3f} "
                  f"rmsd={ev['rmsd']:.3f} seam={ev['seam']:.2f} size={ev['size']:.2f}  "
                  f"{(time.time() - t0) / max(1, step):.2f}s/step", flush=True)
            if step > 0 and ev["score"] >= best:
                best = ev["score"]
                best_path = os.path.abspath(os.path.join(data, f"fold_{run_id}_gen{step}_{ev['score']:.4f}.pt"))
                torch.save({"_sheet_fold": True, "state_dict": nca.state_dict(), "cfg": cfg, "step": step,
                            "metrics": ev, "run": run_id}, best_path)
            write_status(status, {"gen": step, "best": max(best, 0.0), "best_path": best_path,
                                  "hist_row": [step, ev["score"], ev["success"], ev["rmsd"], ev["seam"], loss]})
    write_status(status, {"status": "done", "gen": steps, "best": best, "best_path": best_path})
    print(f"Best: score {best:.3f} saved {best_path}", flush=True)
    return best_path


def train(run_id: str, status: str = None, data: str = "data", **kw):
    cfg = {**DEFAULTS, **kw}
    if int(cfg.get("grow", 0)) == 2:
        return train_growsheet(run_id, status, data, cfg)
    if int(cfg.get("grow", 0)):
        return train_grow(run_id, status, data, cfg)
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    seed = int(run_id, 16)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    lat = cfg["lattice"]
    nca = FoldNCA(cfg["hidden"], cfg["mlp"], cfg["sense"], cfg["fire"], cfg["max_move"], lattice=lat,
                  hold=cfg["hold"])
    opt = torch.optim.Adam(nca.parameters(), lr=cfg["lr"])
    steps = int(cfg["steps"])
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(steps * 0.6), int(steps * 0.85)], 0.3)
    scan = cfg["target"] != "cylinder"
    target = (scan_target(cfg["target"], cfg["width"], cfg["length"], lat, n=int(cfg["scan_points"])) if scan
              else cylinder(cfg["width"], cfg["length"], lat))
    loss_fn = chamfer_loss if scan else pair_loss
    ho = flat_sheet(cfg["heldout_n"], cfg["width"], cfg["length"], cfg["noise"], torch.Generator().manual_seed(4242), lat)
    os.makedirs(data, exist_ok=True)
    write_status(status, {"status": "running", "gen": 0, "total": steps, "pid": os.getpid(), "settings": cfg})
    print(f"sheet_fold {run_id}: {lat} sheet{' (edges held)' if cfg['hold'] != 'none' else ''}{', target ' + os.path.basename(cfg['target']) if scan else ''} {cfg['width']}x{cfg['length']}, sense {cfg['sense']}, hidden {cfg['hidden']}, "
          f"mlp {cfg['mlp']}, batch {cfg['batch']}, ticks {cfg['ticks_min']}-{cfg['ticks_max']}, noise {cfg['noise']}, "
          f"lr {cfg['lr']}, {steps} steps", flush=True)
    best, best_path, t0 = -1.0, None, time.time()
    for step in range(steps + 1):
        loss = float("nan")
        if step > 0:
            x0 = flat_sheet(cfg["batch"], cfg["width"], cfg["length"], cfg["noise"], gen, lat)
            ticks = int(torch.randint(cfg["ticks_min"], cfg["ticks_max"] + 1, (1,), generator=gen))
            x, _ = rollout(nca, x0, ticks, gen)
            lv = loss_fn(x, target)
            opt.zero_grad()
            lv.backward()
            for p in nca.parameters():  # per-parameter gradient normalisation (Mordvintsev et al.)
                if p.grad is not None:
                    p.grad /= p.grad.norm() + 1e-8
            opt.step()
            sched.step()
            loss = float(lv)
        if step % cfg["eval_every"] == 0 or step == steps:
            ev = evaluate(nca, cfg, ho, cfg["eval_ticks"])
            print(f"Step {step}/{steps} loss={loss:.4f} | held-out: score={ev['score']:.3f} success={ev['success']:.3f} "
                  f"rmsd={ev['rmsd']:.3f} seam={ev['seam']:.2f}  {(time.time() - t0) / max(1, step):.2f}s/step",
                  flush=True)
            if step > 0 and ev["score"] >= best:
                best = ev["score"]
                best_path = os.path.abspath(os.path.join(data, f"fold_{run_id}_gen{step}_{ev['score']:.4f}.pt"))
                torch.save({"_sheet_fold": True, "state_dict": nca.state_dict(), "cfg": cfg, "step": step,
                            "metrics": ev, "run": run_id}, best_path)
            write_status(status, {"gen": step, "best": max(best, 0.0), "best_path": best_path,
                                  "hist_row": [step, ev["score"], ev["success"], ev["rmsd"], ev["seam"], loss]})
    write_status(status, {"status": "done", "gen": steps, "best": best, "best_path": best_path})
    print(f"Best: score {best:.3f} saved {best_path}", flush=True)
    return best_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--status")
    ap.add_argument("--data", default="data")
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    a = vars(ap.parse_args())
    train(a.pop("run_id"), a.pop("status"), a.pop("data"), **a)


if __name__ == "__main__":
    main()
