"""Stability — bistable medium. Does a bistable medium (hill n = 2) make the learned switch more stable?

Everything this experiment is lives in this folder:
  code/              commit 9ab59b1 (branch bistable-v17), byte for byte: model, medium, loss, training, evals
  replay.py          how a checkpoint plays: cases, layouts, stepping, the decoder's verdict
  render.py          how a frame is drawn
  scripts/           this experiment's own tools (eval_fresh.py: code/scripts/eval_fresh.py with one fix)
  experiment.json    what the Explorer shows: question, answer, tags, runs

The viewer talks to it only through these functions, in this experiment's own process.
"""
from __future__ import annotations

import os

import declare
import replay

HERE = os.path.dirname(os.path.abspath(__file__))

# Each thumbnail case, and the viewer's first view: unseen random layouts with fixed seeds, because this
# run trained on random layouts.
VIEWS = [{"case": "10", "layout": "random", "seed": 7770}, {"case": "11", "layout": "random", "seed": 7771}]


def open_sim(ckpt: str):
    return declare.Declared(replay.Replay(ckpt), ckpt)


def views(sim) -> list:
    return VIEWS


def train_command(opts: dict) -> dict:
    """f7ff's own launch: warm start from 99cf gen 610 with its optimizer (seeds/: restored from commit c13b052; it is no longer in data/), random layouts, lr 3e-4, 2000 steps.
    The bistable ramp (n 1 → 2, g_max 0.78 → 2, beacon g 0.65 → 1.2) is in code/config.py.
    opts: model (checkpoint to start from), steps, lr, layout."""
    argv = ["code/main.py", "--train", "--headless",
            "--layout", str(opts.get("layout") or "random"),
            "--steps", str(int(opts.get("steps") or 2000)),
            "--lr", str(float(opts.get("lr") or 3e-4)),
            "--model", str(_seed(opts.get("model") or os.path.join(HERE, "seeds", "route_99cf_gen610_0.9844_cov0.451.pt")))]
    # this code only adds files under data/ (checkpoints, data/jobs), so its runs can go in the shared Library
    return {"argv": argv, "env": {}, "data": "shared"}


def eval_command(ckpt: str, opts: dict) -> dict:
    """The fresh held-out test: seed 777, 1024 episodes (99.6% for f7ff gen 1950)."""
    argv = ["scripts/eval_fresh.py", ckpt, "--n", str(int(opts.get("n") or 1024)),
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
