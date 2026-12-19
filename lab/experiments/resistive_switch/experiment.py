"""V3 — learned CA switch on a resistive medium. Does a resistive medium let the switch work on any layout?

Everything this experiment is lives in this folder:
  code/              commit cd33dcb (V3.0 + its main.py indentation repair), byte for byte: model, medium, decoder, loss, training, evals
  replay.py          how a checkpoint plays: cases, layouts, stepping, the decoder's verdict
  render.py          how a frame is drawn
  experiment.json    what the Explorer shows, and its runs

The viewer talks to it only through these functions, in this experiment's own process.
"""
from __future__ import annotations

import json
import os
import re

import declare
import replay

HERE = os.path.dirname(os.path.abspath(__file__))
META = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiment.json")))


def open_sim(ckpt: str):
    return declare.Declared(replay.Replay(ckpt), ckpt)


def views(sim) -> list:
    """Unseen random layouts with fixed seeds; a run that never left the fixed layout shows that layout."""
    m = re.search(r"route_([0-9a-f]{4})_", os.path.basename(getattr(sim, "path", "")))
    layout = META["runs"].get(m.group(1) if m else "", {}).get("layout", "random")
    if layout == "fixed":
        return [{"case": "10", "layout": "fixed"}, {"case": "11", "layout": "fixed"}]
    return [{"case": "10", "layout": "random", "seed": 7770}, {"case": "11", "layout": "random", "seed": 7771}]


def train_command(opts: dict) -> dict:
    """7fae's own launch: resume 8708 gen 50 with its optimizer, random layouts, lr 1e-4, no lr warmup.
    (1810, 80f6, 8708 and 33da trained with the decoder at scale 8, before this code; d31d and f17a added a
    conductance or coverage cost that this code doesn't have. All of them replay exactly here.)
    opts: model (checkpoint to start from), steps, lr, layout."""
    argv = ["code/main.py", "--train", "--headless",
            "--layout", str(opts.get("layout") or "random"),
            "--steps", str(int(opts.get("steps") or 2000)),
            "--lr", str(float(opts.get("lr") or 1e-4)),
            "--lr-warmup-steps", str(int(opts.get("lr_warmup_steps") or 0)),
            "--model", str(_seed(opts.get("model") or os.path.join(HERE, "..", "..", "..", "data", "route_8708_gen50_0.9844_cov0.259.pt")))]
    # this code only adds files under data/ (checkpoints, data/jobs), so its runs can go in the shared Library
    return {"argv": argv, "env": {}, "data": "shared"}


def eval_command(ckpt: str, opts: dict) -> dict:
    """The fresh held-out test: seed 777, 1024 episodes (99.5% for 7fae gen 250)."""
    argv = ["code/scripts/eval_fresh.py", ckpt, "--n", str(int(opts.get("n") or 1024)),
            "--seed", str(int(opts.get("seed") or 777))]
    if opts.get("json"):
        argv += ["--json", str(opts["json"])]
    return {"argv": argv, "env": {}, "data": "shared"}


def _seed(path: str) -> str:
    """The checkpoint to start from. This code trains from scratch, silently, when it can't find it: refuse."""
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no checkpoint to start from at {path}")
    return path


# -- beside the sim: training progress and evaluations (panels.py) ------------------------------------------
def train_panel(status: str, log: str = None) -> dict:
    import panels
    return panels.train_panel(status, log)


def eval_suite(ckpt: str, run: str, data: str) -> list:
    import panels
    return panels.eval_suite(ckpt, run, data)


def eval_rows(run: str, files: list) -> dict:
    import panels
    return panels.eval_rows(run, files)


# -- what the viewer shows about a run: its tags and its settings (lab/kit/run_info.py) ----------------------
RUN_MEDIUM = "router"  # a waveguide-router checkpoint: excitable or resistive (by its event threshold), its wave channels
RUN_PREFIX = 'route_'  # its checkpoints' name prefix, for the Configuration pane's model spec


def run_facts(run: str, job_path: str = None, ckpt: str = None) -> dict:
    """The run's Explorer tags: {layout, medium, channels}."""
    import run_info
    return run_info.facts(run, job_path, ckpt, RUN_MEDIUM)


def run_config(run: str, job_path: str = None, data: str = None) -> dict:
    """The Configuration pane's sections, and the settings the Explorer compares between runs."""
    import run_info
    return run_info.config(run, job_path, data, RUN_PREFIX)
