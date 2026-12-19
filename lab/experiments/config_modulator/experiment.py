"""Wave transistor — config + modulator

Everything this experiment is lives in this folder:
  versions/<v>/      the frozen code of each version its runs were trained with (FROZEN.txt);
                     experiment.json says which run uses which
  sim_base.py, render.py   the case/marker types and drawing this replay uses
  replay.py          how a checkpoint plays: cases, layouts, stepping, the model's verdict
  declare.py         what the viewer shows around it: toolbar, episode charts, each tick's values
  panels.py          its training panel and its evaluations
  scripts/           its own tools
  experiment.json    what the Explorer shows, its runs, and how it trains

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
    m = re.match(r"(?:route|cnn|cnn_field|cnn_es|quantum|quantum2)_([0-9a-f]{4})_gen", os.path.basename(ckpt))
    return m.group(1) if m else ""


def open_sim(ckpt: str):
    import torch

    import replay
    run = META["runs"].get(_run(ckpt), {})
    if run.get("unavailable"):
        raise RuntimeError(run["unavailable"])
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    sim = declare.Declared(replay.build(ckpt, blob, META.get("sim_family", META["family"]), run), ckpt)
    if run.get("fidelity"):  # this replay is known not to be the code that trained it
        sim._fidelity = (run["fidelity"], run.get("fidelity_note", ""))
    return sim


def views(sim) -> list:
    """Each thumbnail case, and the viewer's first view. A run trained on random layouts shows each case on
    its own unseen random layout (fixed seeds); otherwise each case on its default layout."""
    run = META["runs"].get(_run(sim.path), {})
    cases = [c.id for c in sim.cases()][:4]
    if run.get("layout") == "random" and "random" in (sim.info.get("layouts") or []):
        return [{"case": c, "layout": "random", "seed": 7770 + i} for i, c in enumerate(cases)]
    first = (sim.info.get("layouts") or ["fixed"])[0]
    return [{"case": c, "layout": first} for c in cases]


def train_command(opts: dict) -> dict:
    """How this experiment's code trains (experiment.json "train"). opts: model, steps, layout."""
    t = META.get("train")
    if not t:
        raise RuntimeError("no training entry is known for this experiment's code")
    argv = list(t["argv"])
    if "--steps" in t.get("flags", []):
        argv += ["--steps", str(int(opts.get("steps") or t.get("steps", 2000)))]
    if "--layout" in t.get("flags", []) and (opts.get("layout") or t.get("layout")):
        argv += ["--layout", str(opts.get("layout") or t.get("layout"))]
    if "--model" in t.get("flags", []) and opts.get("model"):
        path = os.path.abspath(str(opts["model"]))
        if not os.path.isfile(path):  # this code may train from scratch, silently, without it: refuse
            raise FileNotFoundError(f"no checkpoint to start from at {path}")
        argv += ["--model", path]
    return {"argv": argv, "env": {}, "data": t.get("data", "own"), "note": t.get("note", "")}


def eval_command(ckpt: str, opts: dict) -> dict:
    import panels
    steps = panels.eval_suite(ckpt, _run(ckpt), opts.get("data") or os.path.join(HERE, "runs"))
    return steps[0]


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
