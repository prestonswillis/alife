"""A neural CA growing a closed triangle mesh from a prism into a cylinder in 3-D

Everything this experiment is lives in this folder:
  src/               the working code: mesh_grow/ (model, training), scripts/ (training job, held-out eval), tests/
  code -> src        the code a run without a frozen version replays with
  versions/<v>/      src/ frozen for each run (scripts/whatif.py --experiment mesh_grow)
  replay.py, render.py   how a checkpoint plays in the viewer: the mesh drawn from an oblique camera
  panels.py          its training panel and its evaluations
  experiment.json    what the Explorer shows, and what the code's entry points are

The viewer talks to it only through these functions, in this experiment's own process (one per code version).
"""
from __future__ import annotations

import json
import os
import re

import declare

HERE = os.path.dirname(os.path.abspath(__file__))
META = json.load(open(os.path.join(HERE, "experiment.json")))


def _run(ckpt: str) -> str:
    m = re.match(r"grow_([0-9a-f]{4})_gen", os.path.basename(ckpt))
    return m.group(1) if m else ""


def open_sim(ckpt: str):
    import torch

    import replay
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    return declare.Declared(replay.build(ckpt, blob, META["sim_family"], META["runs"].get(_run(ckpt), {})), ckpt)


def views(sim) -> list:
    """Thumbnails: the growth from the first held-out start, then from a rough one."""
    return [{"case": c.id, "layout": "fixed"} for c in sim.cases()]


def train_panel(status: str, log: str = None) -> dict:
    import panels
    return panels.train_panel(status, log)


def eval_suite(ckpt: str, run: str, data: str) -> list:
    import panels
    return panels.eval_suite(ckpt, run, data)


def eval_command(ckpt: str, opts: dict) -> dict:
    return eval_suite(ckpt, _run(ckpt), opts.get("data") or os.path.join(HERE, "runs"))[0]


def eval_rows(run: str, files: list) -> dict:
    import panels
    return panels.eval_rows(run, files)


# -- scripts/whatif.py --experiment mesh_grow ----------------------------------------------------------------
def whatif_defaults() -> dict:
    from mesh_grow.train import DEFAULTS
    return dict(DEFAULTS)


def whatif_knobs() -> dict:
    return {k: [v, "mesh_grow.train DEFAULTS"] for k, v in whatif_defaults().items()}


def whatif_replay(kw: dict) -> str:
    return "mesh_grow"


def whatif_job(kw: dict, status: str, run_id: str) -> dict:
    return {"argv": ["code/scripts/train_job.py", "--status", status, "--run-id", run_id,
                     "--kwargs-json", json.dumps(kw)], "data": "shared", "stall_from": 0,
            "stall_solved": 0.9,  # the score is 1 - fit error; shaped means error < 0.1, i.e. a score above 0.9
            "job": {"kind": "grow", "source": "fresh prism", "checkpoints": f"data/grow_{run_id}_gen*.pt"}}


# -- what the viewer shows about a run: its tags and its settings (lab/kit/run_info.py) ----------------------
RUN_MEDIUM = "none"  # no medium: the cells alone
RUN_PREFIX = None


def run_facts(run: str, job_path: str = None, ckpt: str = None) -> dict:
    """The run's Explorer tags: {layout, medium, channels}."""
    import run_info
    return run_info.facts(run, job_path, ckpt, RUN_MEDIUM)


def run_config(run: str, job_path: str = None, data: str = None) -> dict:
    """The Configuration pane's sections, and the settings the Explorer compares between runs."""
    import run_info
    return run_info.config(run, job_path, data, RUN_PREFIX)
