"""The wave switch's working code: what new switch runs train with.

Everything this experiment is lives in this folder:
  src/               the switch's working code (main.py, excitable_ca/, its evals, tests); code/ links to it
  versions/<v>/      src/ as each run trained with it, frozen at launch (lab/freeze.py freeze_src)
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
    return declare.Declared(replay.build(ckpt, blob, META.get("sim_family", META["family"]), run), ckpt)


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


# -- what scripts/whatif.py asks this experiment (it knows nothing about the switch itself) ---------------------
def whatif_knobs() -> dict:
    """Every setting an arm can change: name -> (default for an arm, where that default comes from)."""
    import inspect

    from excitable_ca.routing import train_routing_job
    skip = {"status_writer", "save_dir", "run_id", "device"}
    base = whatif_defaults()
    return {k: [base.get(k, p.default), "main.py --train" if k in base else "train_routing_job"]
            for k, p in inspect.signature(train_routing_job).parameters.items() if k not in skip}


def whatif_defaults() -> dict:
    """The arguments main.py --train passes to train_routing_job (kept in step with main.py)."""
    import config as c
    return dict(
        grid_size=c.GRID_SIZE, steps=c.TRAINING_STEPS, batch_size=c.BATCH_SIZE, lr=c.LEARNING_RATE,
        warmup_steps=c.WARMUP_STEPS, route_steps=c.ROUTE_STEPS, hidden_dim=c.HIDDEN_DIM, mlp_dim=c.MLP_DIM,
        ca_residual_scale=c.CA_RESIDUAL_SCALE, layout=c.LAYOUT, curriculum_fixed_frac=c.CURRICULUM_FIXED_FRAC,
        default_g=c.DEFAULT_G, a_init_g=c.A_INIT_G, fn_weight=c.FN_WEIGHT,
        surrogate_beta=(c.SURROGATE_BETA if c.SURROGATE_BETA > 0 else None), surrogate_height=c.SURROGATE_HEIGHT,
        lr_warmup_steps=c.LR_WARMUP_STEPS, eval_every=c.EVAL_EVERY, save_every=c.SAVE_EVERY,
        heldout_n=c.HELDOUT_N, use_run_theta=False, use_ca_decay=True,
    )


def whatif_replay(kw: dict) -> str:
    """Which experiment replays a run trained with these settings (the medium-free arms have their own)."""
    return META["src"]["freeze_into"].get(str(kw.get("medium") or ""), "wave_switch")


def _flat_until(kw: dict) -> int:
    """The step until which the held-out score (random layouts) isn't expected to move: a curriculum trains on
    the fixed layout first, and "mixed" ramps from it to random ones. whatif judges stalls only after it."""
    steps = int(kw.get("steps") or 0)
    lay = str(kw.get("layout") or "")
    if lay.startswith("curriculum"):
        return int(float(kw.get("curriculum_fixed_frac") or 0.5) * steps)
    if lay == "mixed":
        return int(float(kw.get("mixed_ramp_frac") or 0.5) * steps)
    return 0


def whatif_job(kw: dict, status: str, run_id: str) -> dict:
    """The training job for one arm: the frozen code's scripts/train_job.py (lab.command resolves code/)."""
    return {"argv": ["code/scripts/train_job.py", "--status", status, "--run-id", run_id,
                     "--kwargs-json", json.dumps(kw)], "data": "shared",
            "stall_from": _flat_until(kw),
            "job": {"kind": "route", "logic": "transistor", "layout": kw.get("layout"),
                    "source": os.path.basename(kw.get("seed_path") or "") or "fresh waveguide router",
                    "checkpoints": f"data/route_{run_id}_gen*.pt"}}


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
