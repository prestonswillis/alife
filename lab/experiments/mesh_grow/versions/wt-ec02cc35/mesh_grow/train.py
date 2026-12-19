"""Train the growing-mesh NCA.

    python3 -m mesh_grow.train --run-id 1a2b --steps 1500 [--grow 0] [--status data/jobs/<job>.json]

Checkpoints: data/grow_<run>_gen<N>_<score>.pt (best training held-out score so far). With --status, writes the job
file the viewer reads: hist rows [step, score, success, rmsd, faces, loss], score = mean of max(0, 1 - fit).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from .model import Batch, GrowNCA, start_mesh, teacher_loss, Target, cylinder_points, loss_fn, measure, measure_surface, rollout, surface_loss

DEFAULTS = dict(steps=1500, batch=8, hidden=16, mlp=128, lr=2e-3, ticks_min=40, ticks_max=64, noise=0.05,
                fire=0.5, max_move=0.6, split_len=2.0, max_faces=512, grow=1, eval_every=25, heldout_n=32,
                eval_ticks=56, target_points=2048, target="cylinder", score="cells",
                edge_weight=0.0, area_weight=0.0, split_per_tick=0, body_map=0, copy_tags=0,
                teacher="", teacher_weight=0.0, teacher_every=4,
                split_bend=0.0, split_min=0.0, split_max=0.0, control="move", relax_iters=10,
                morph_channels=0, morph_spread=0.0, morph_leak=0.0, morph_steps=4,
                momentum=0.0, pos_smooth=0.0, shape_leak=0.0, shape_iters=10, shape_gain=4.0,
                shape_scale=0.0)
# shape_leak > 0: each cell's moves are summed, with that leak per tick, into its offset from its neighbours' mean, and
# the mesh relaxes (shape_iters sweeps, centre fixed) to those offsets. 0: off (as before).
# momentum > 0: each cell moves by a leaky average of its moves (v <- m*v + (1-m)*move); pos_smooth > 0: after moving,
# each cell goes that share of the way to its neighbours' mean. 0: off (as before).
# morph_channels > 0: that many hidden channels (the last) are morphogens: each tick, before the rule, they spread to
# neighbours (morph_steps substeps of morph_spread) and fade (morph_leak). 0: none (as before).
# control: "move" (as before) lets each cell move itself; "bend" has each cell set how sharply the surface folds at it
# while edges grow on a fixed schedule (1.1x split_len until the triangle cap, then 0.8x); "length" has each cell set
# the rest length of its edges
# (its last hidden channel, exp of it), and the mesh relaxes to them for relax_iters sweeps each tick.
# split_bend > 0: split edges where the surface bends by more than split_bend degrees (if longer than split_min), or
# any edge longer than split_max, sharpest first, instead of every edge longer than split_len (0: by length).
# teacher: a shrink path (mesh_grow.shrink) of the target; while training, every teacher_every ticks the mesh is also
# scored against the path's shape at its own triangle count, weighted by teacher_weight ("": none, as before).
# Only training uses it: evaluation and the viewer grow from the seed alone, scored as before.
# copy_tags: 1 makes a split's new cell copy one parent's body-map address (the edge's first endpoint) instead of
# averaging the two, so each starting cell founds a patch with one address (0: average, as before).
# body_map: 3 gives each starting cell its own position (x2) in hidden channels 0-2, which the rule never changes;
# a cell made by a split averages its parents', so every cell carries where on the prism it came from (0: none).
# edge_weight, area_weight (score="surface"): penalties against stretched links and folds (0: none, as before).
# split_per_tick: at most this many edge splits per mesh per tick (0: no limit, as before).
# score: "cells" (as before) scores the cells (the mesh's corners) against the target's points; "surface" scores
# points spread over the mesh's triangles against the target's surface, both ways, and trains on that.


def target_of(cfg):
    """The cylinder's points (as before), or a Target for a scan."""
    if cfg.get("target", "cylinder") == "cylinder" and cfg.get("score", "cells") == "cells":
        return cylinder_points(int(cfg["target_points"]))
    return Target(cfg.get("target", "cylinder"), int(cfg["target_points"]))


def measure_of(cfg, b, pts, volume=False):
    return measure_surface(b, pts, volume) if cfg.get("score", "cells") == "surface" else measure(b, pts)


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


def make_nca(cfg) -> GrowNCA:
    return GrowNCA(int(cfg["hidden"]), int(cfg["mlp"]), float(cfg["fire"]), float(cfg["max_move"]),
                   split_len=float(cfg["split_len"]), max_faces=int(cfg["max_faces"]), grow=bool(int(cfg["grow"])),
                   split_per_tick=int(cfg.get("split_per_tick", 0)), body_map=int(cfg.get("body_map", 0)),
                   copy_tags=bool(int(cfg.get("copy_tags", 0))),
                   split_bend=float(cfg.get("split_bend", 0.0)), split_min=float(cfg.get("split_min", 0.0)),
                   split_max=float(cfg.get("split_max", 0.0)), control=cfg.get("control", "move"),
                   relax_iters=int(cfg.get("relax_iters", 10)), morph_channels=int(cfg.get("morph_channels", 0)),
                   morph_spread=float(cfg.get("morph_spread", 0.0)), morph_leak=float(cfg.get("morph_leak", 0.0)),
                   morph_steps=int(cfg.get("morph_steps", 4)), momentum=float(cfg.get("momentum", 0.0)),
                   pos_smooth=float(cfg.get("pos_smooth", 0.0)), shape_leak=float(cfg.get("shape_leak", 0.0)),
                   shape_iters=int(cfg.get("shape_iters", 10)), shape_gain=float(cfg.get("shape_gain", 4.0)),
                   shape_scale=float(cfg.get("shape_scale", 0.0)))


def start(cfg, n, noise, seed) -> Batch:
    b = Batch.start(n, bool(int(cfg["grow"])), int(cfg["max_faces"]), noise, torch.Generator().manual_seed(seed),
                    int(cfg["hidden"]))
    k = int(cfg.get("body_map", 0))
    if k:
        v = torch.from_numpy(start_mesh(bool(int(cfg["grow"])), int(cfg["max_faces"]))[0]).float()
        for h in b.hs:
            h[:, :k] = 2.0 * v[:, :k]
    return b


@torch.no_grad()
def evaluate(nca, cfg, pts, n, ticks, seed=4242):
    b = start(cfg, n, float(cfg["noise"]), seed)
    rollout(nca, b, ticks, torch.Generator().manual_seed(seed + 1))
    m = measure_of(cfg, b, pts)
    return {"score": float((1 - m["rmsd"]).clamp(min=0).mean()), "success": float(m["success"].mean()),
            "rmsd": float(m["rmsd"].mean()), "faces": float(m["faces"].mean())}


def train(run_id: str, status: str = None, data: str = "data", **kw):
    cfg = {**DEFAULTS, **kw}
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    seed = int(run_id, 16)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    nca = make_nca(cfg)
    opt = torch.optim.Adam(nca.parameters(), lr=cfg["lr"])
    steps = int(cfg["steps"])
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(steps * 0.6), int(steps * 0.85)], 0.3)
    pts = target_of(cfg)
    path = torch.load(cfg["teacher"], weights_only=False)["path"] if cfg.get("teacher") else None
    os.makedirs(data, exist_ok=True)
    write_status(status, {"status": "running", "gen": 0, "total": steps, "pid": os.getpid(), "settings": cfg})
    print(f"mesh_grow {run_id}: {'growing from a prism' if int(cfg['grow']) else 'fixed mesh'}"
          f"{'' if cfg['target'] == 'cylinder' else ', target ' + os.path.basename(cfg['target'])}, up to "
          f"{cfg['max_faces']} triangles, split at {cfg['split_len']}, hidden {cfg['hidden']}, mlp {cfg['mlp']}, "
          f"batch {cfg['batch']}, ticks {cfg['ticks_min']}-{cfg['ticks_max']}, noise {cfg['noise']}, lr {cfg['lr']}, "
          f"{steps} steps{', scored surface to surface' if cfg['score'] == 'surface' else ''}"
          f"{', edge penalty %g' % cfg['edge_weight'] if cfg['edge_weight'] else ''}"
          f"{', area penalty %g' % cfg['area_weight'] if cfg['area_weight'] else ''}"
          f"{', %d splits a tick' % cfg['split_per_tick'] if cfg['split_per_tick'] else ''}"
          f"{', inherited body map' if cfg['body_map'] else ''}{' (copied from one parent)' if cfg['copy_tags'] else ''}"
          f"{', shrink-path teacher x%g' % cfg['teacher_weight'] if cfg['teacher'] else ''}"
          f"{', split by bend > %g deg (edges %g-%g)' % (cfg['split_bend'], cfg['split_min'], cfg['split_max']) if cfg['split_bend'] else ''}"
          f"{', cells set edge lengths (%d relax sweeps)' % cfg['relax_iters'] if cfg['control'] == 'length' else ''}"
          f"{', cells set their bend (%d relax sweeps)' % cfg['relax_iters'] if cfg['control'] == 'bend' else ''}"
          f"{', %d morphogens (spread %g x%d, leak %g)' % (cfg['morph_channels'], cfg['morph_spread'], cfg['morph_steps'], cfg['morph_leak']) if cfg['morph_channels'] else ''}"
          f"{', motion momentum %g, smoothing %g' % (cfg['momentum'], cfg['pos_smooth']) if cfg['momentum'] or cfg['pos_smooth'] else ''}"
          f"{', leaky shape (leak %g, %d sweeps)' % (cfg['shape_leak'], cfg['shape_iters']) if cfg['shape_leak'] else ''}",
          flush=True)
    best, best_path, t0 = -1.0, None, time.time()
    for step in range(steps + 1):
        loss = float("nan")
        if step > 0:
            b = start(cfg, int(cfg["batch"]), float(cfg["noise"]), int(torch.randint(0, 2 ** 31, (1,), generator=gen)))
            ticks = int(torch.randint(cfg["ticks_min"], cfg["ticks_max"] + 1, (1,), generator=gen))
            if path is None:
                rollout(nca, b, ticks, gen)
                lt = 0.0
            else:  # the teacher's shape along the way
                terms = []
                for k in range(1, ticks + 1):
                    nca.tick(b, gen)
                    if k % int(cfg["teacher_every"]) == 0:
                        terms.append(teacher_loss(b, path, gen))
                lt = float(cfg["teacher_weight"]) * torch.stack(terms).mean()
            lv = lt + (surface_loss(b, pts, gen, float(cfg["edge_weight"]), float(cfg["area_weight"]), float(cfg["split_len"]))
                  if cfg["score"] == "surface" else loss_fn(b, pts))
            opt.zero_grad()
            lv.backward()
            for p in nca.parameters():  # per-parameter gradient normalisation (Mordvintsev et al.)
                if p.grad is not None:
                    p.grad /= p.grad.norm() + 1e-8
            opt.step()
            sched.step()
            loss = float(lv)
        if step % cfg["eval_every"] == 0 or step == steps:
            ev = evaluate(nca, cfg, pts, int(cfg["heldout_n"]), int(cfg["eval_ticks"]))
            print(f"Step {step}/{steps} loss={loss:.4f} | held-out: score={ev['score']:.3f} success={ev['success']:.3f} "
                  f"fit={ev['rmsd']:.3f} faces={ev['faces']:.0f}  {(time.time() - t0) / max(1, step):.2f}s/step",
                  flush=True)
            if step > 0 and ev["score"] >= best:
                best = ev["score"]
                best_path = os.path.abspath(os.path.join(data, f"grow_{run_id}_gen{step}_{ev['score']:.4f}.pt"))
                torch.save({"_mesh_grow": True, "state_dict": nca.state_dict(), "cfg": cfg, "step": step,
                            "metrics": ev, "run": run_id}, best_path)
            write_status(status, {"gen": step, "best": max(best, 0.0), "best_path": best_path,
                                  "hist_row": [step, ev["score"], ev["success"], ev["rmsd"], ev["faces"], loss]})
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
