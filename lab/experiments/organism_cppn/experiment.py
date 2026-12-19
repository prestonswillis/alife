"""Organism — CPPN-written weights. Does letting a CPPN write the CNN's weights give a cleaner organism?

Everything this experiment is lives in this folder:
  code/              commit 9c5692a (Dec 2025 "polished sim + organism"), byte for byte: CPPN, CNN, physics,
                     energy rules, genetic algorithm, scoring, renderer
  replay.py          how a checkpoint plays, drawn by the code's own renderer
  render.py          fallback drawing
  scripts/score.py   training's own score for a checkpoint
  experiment.json    what the Explorer shows, and its runs

Training runs in runs/ (its own data/ folder): this code deletes data/cnn_*.pt when training starts.
"""
from __future__ import annotations

import declare
import replay


def open_sim(ckpt: str):
    return declare.Declared(replay.Replay(ckpt), ckpt)


def views(sim) -> list:
    return [{"case": "grow", "layout": "fixed"}]


def train_command(opts: dict) -> dict:
    """The code's own GA (settings in code/config.py). opts: load (continue from the latest in runs/data)."""
    argv = ["code/main.py", "--train"] + (["--load"] if opts.get("load") else [])
    return {"argv": argv, "env": {}, "note": "opens its own matplotlib fitness plots"}


def eval_command(ckpt: str, opts: dict) -> dict:
    return {"argv": ["scripts/score.py", ckpt] + (["--json", str(opts["json"])] if opts.get("json") else []), "env": {}}


# -- beside the sim: the GA's progress and the replay score (panels.py) -------------------------------------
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
RUN_MEDIUM = "none"  # no medium
RUN_PREFIX = None  # its checkpoints' name prefix, for the Configuration pane's model spec


def run_facts(run: str, job_path: str = None, ckpt: str = None) -> dict:
    """The run's Explorer tags: {layout, medium, channels}."""
    import run_info
    return run_info.facts(run, job_path, ckpt, RUN_MEDIUM)


def run_config(run: str, job_path: str = None, data: str = None) -> dict:
    """The Configuration pane's sections, and the settings the Explorer compares between runs."""
    import run_info
    return run_info.config(run, job_path, data, RUN_PREFIX)
