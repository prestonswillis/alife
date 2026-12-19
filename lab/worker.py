"""One experiment's process. Knows nothing about any experiment: it puts the experiment's own code first on
the import path, imports its experiment.py, and answers requests from the viewer over stdin/stdout.

    python3 lab/worker.py <experiment folder> [<its code folder>]

Request: one JSON line {"op": ..., "h": sim handle, ...}.
Reply:   one JSON line {"ok": true, "result": ..., "bin": n} followed by n raw bytes (a frame's RGBA), or
         {"ok": false, "error": "..."}.
Anything the experiment prints goes to stderr, so it can't break the replies.
"""
from __future__ import annotations

import json
import os
import sys
import traceback

EXP = os.path.abspath(sys.argv[1])
CODE = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(EXP, "code")  # one code version
os.environ["LAB_CODE"] = CODE  # which version this process runs (sim_base.code_version)
os.environ["LAB_EXP"] = EXP  # which experiment (lab/kit's shared modules read it)
KIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kit")  # what every experiment shares

# Only this experiment: drop lab/ (this script's folder) and the repo root from the import path.
_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") not in (_here, _root)]
sys.path[0:0] = [EXP, CODE, KIT]  # an experiment's own module wins over the kit's

# Replies go out on a private copy of stdout; fd 1 itself (Python or C prints) now goes to stderr.
_out = os.fdopen(os.dup(1), "wb", buffering=0)
os.dup2(2, 1)
sys.stdout = sys.stderr

import numpy as np  # noqa: E402

import experiment  # noqa: E402  (the experiment's own experiment.py)

sims = {}
_next = [1]
FUNCTIONS = ("train_command", "eval_command", "train_panel", "eval_suite", "eval_rows",
             "whatif_knobs", "whatif_defaults", "whatif_job", "whatif_replay",  # these four: scripts/whatif.py
             "run_facts", "run_config")  # these two: the Explorer's tags and the Configuration pane


def _json(x):
    if isinstance(x, dict):
        return {str(k): _json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if hasattr(x, "__dict__") and not isinstance(x, type):
        return _json(vars(x))
    return x


def handle(req):
    op = req["op"]
    if op == "open":
        sim = experiment.open_sim(req["ckpt"])
        h = _next[0]
        _next[0] += 1
        sims[h] = sim
        return {"h": h, "info": sim.info, "views": experiment.views(sim)}, b""
    if op == "fn":  # one of the experiment's module functions (see lab/README.md)
        name = req["name"]
        if name not in FUNCTIONS or not hasattr(experiment, name):
            raise ValueError(f"this experiment has no {name}()")
        return getattr(experiment, name)(**(req.get("kwargs") or {})), b""
    if op != "close" and req.get("h") not in sims:
        raise LookupError(f"no open sim {req.get('h')}")  # the host reopens it (see host.RemoteSim._call)
    sim = sims.get(req["h"])
    if op == "close":
        sims.pop(req["h"], None)
        return None, b""
    if op == "reset":
        sim.reset(req.get("case"), req.get("layout"), req.get("seed"))
    elif op == "step":
        sim.past_end = bool(req.get("past_end", False))
        sim.step(int(req.get("n", 1)))
    elif op == "control":  # one of the sim's own controls (info["controls"])
        sim.control(req["id"], req.get("value"))
    elif op == "outcome":
        return sim.outcome(), b""
    if op in ("reset", "step", "frame", "control"):
        rgba, meta = sim.frame(req.get("layers"))
        rgba = np.ascontiguousarray(rgba, dtype=np.uint8)
        state = {"tick": sim.tick, "done": bool(sim.done()), "case": sim.case,
                 "meta": meta, "h": int(rgba.shape[0]), "w": int(rgba.shape[1])}
        if op in ("reset", "control"):
            state["info"] = sim.info
        return state, rgba.tobytes()
    raise ValueError(f"unknown op {op}")


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            result, blob = handle(json.loads(line))
            head = {"ok": True, "result": _json(result), "bin": len(blob)}
        except Exception as e:
            traceback.print_exc()
            head, blob = {"ok": False, "error": f"{type(e).__name__}: {e}", "bin": 0}, b""
        _out.write((json.dumps(head, separators=(",", ":")) + "\n").encode() + blob)


if __name__ == "__main__":
    main()
