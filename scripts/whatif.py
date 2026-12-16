#!/usr/bin/env python3
"""Experiment helper for the /whatif skill: train arms, run evals, compare them.

    # Train one arm (blocks until done; prints a JSON summary). Any train_routing_job argument can be set.
    python3 scripts/whatif.py train --slug fn-weight --arm treatment --set fn_weight=4 --set steps=300

    # Run part or all of the eval suite on a checkpoint (blocks; prints the files written).
    python3 scripts/whatif.py eval data/route_ab12_gen300_*.pt --only heldout,ablations

    # Compare two checkpoints' saved evals (markdown table, two-proportion z-tests).
    python3 scripts/whatif.py compare --control CKPT_A --treatment CKPT_B

    # List the settings an arm can change, with the defaults main.py --train uses.
    python3 scripts/whatif.py knobs

Every arm is a normal training job: it writes data/jobs/<id>.json + .log, so it shows under LIVE in the
web viewer, and its checkpoints are data/route_<run>_gen<N>_*.pt like any other run.
"""
from __future__ import annotations

import argparse
import ast
import glob
import inspect
import json
import math
import os
import re
import subprocess
import sys
import time
import uuid
from typing import Any, Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DATA = os.path.join(ROOT, "data")
JOBS = os.path.join(DATA, "jobs")
AREAS = os.path.join(DATA, "areas")  # planned areas the viewer's Explorer draws (one JSON per idea)
WHATIF = os.path.join(DATA, "whatif")

CATEGORIES = ("heldout", "ablations", "bradius", "grid", "robust", "threshold", "long")


# ---------------------------------------------------------------- training

def default_kwargs() -> Dict[str, Any]:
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


def train_params() -> Dict[str, Any]:
    from excitable_ca.routing import train_routing_job

    skip = {"status_writer", "save_dir", "run_id", "device"}
    return {k: p.default for k, p in inspect.signature(train_routing_job).parameters.items() if k not in skip}


def parse_set(items: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for item in items or []:
        k, sep, v = item.partition("=")
        if not sep:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        try:
            out[k.strip()] = ast.literal_eval(v.strip())
        except (ValueError, SyntaxError):
            out[k.strip()] = v.strip()  # bare strings like layout=random
    return out


def write_status(path: str, update: Dict[str, Any]) -> None:
    """Same merge-and-append semantics as main.write_job_status (the viewer reads these files)."""
    data: Dict[str, Any] = {}
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f) or {}
        except (OSError, ValueError):
            data = {}
    update = dict(update)
    row = update.pop("hist_row", None)
    data.update(update)
    if row is not None:
        data["hist"] = list(data.get("hist") or []) + [row]
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def cmd_run(args) -> None:
    """Child process: actually trains (stdout goes to the job log)."""
    from excitable_ca.routing import train_routing_job

    kw = json.loads(args.kwargs_json)
    status_path = args.status
    best = train_routing_job(**kw, status_writer=lambda u: write_status(status_path, u), save_dir="data",
                             run_id=args.run_id)
    write_status(status_path, {"best_path": best})


def cmd_train(args) -> None:
    params = train_params()
    overrides = parse_set(args.set)
    unknown = sorted(set(overrides) - set(params) - {"seed_path"})
    if unknown:
        raise SystemExit(f"unknown setting(s): {', '.join(unknown)}  (see: whatif.py knobs)")
    kw = {**default_kwargs(), **overrides}
    if args.model:
        kw["seed_path"] = args.model
    run_id = args.run_id or uuid.uuid4().hex[:4]  # the run id is also the training seed (int(run_id, 16))
    if glob.glob(os.path.join(DATA, f"route_{run_id}_gen*.pt")):
        raise SystemExit(f"run id {run_id} already has checkpoints; pick another")
    os.makedirs(JOBS, exist_ok=True)
    job_id = uuid.uuid4().hex[:8]
    status = os.path.join(JOBS, f"{job_id}.json")
    log = os.path.join(JOBS, f"{job_id}.log")
    source = os.path.basename(kw.get("seed_path") or "") or "fresh waveguide router"
    write_status(status, {
        "run": run_id, "status": "starting", "gen": 0, "total": int(kw["steps"]), "best": 0.0, "hist": [],
        "kind": "route", "source": source, "logic": "transistor", "layout": kw["layout"],
        "notes": f"whatif {args.slug} · {args.arm}",
        "whatif": {"slug": args.slug, "arm": args.arm, "overrides": overrides},
        **({"area": args.area} if args.area else {}),
    })
    cmd = [sys.executable, "-u", os.path.abspath(__file__), "_run", "--status", status, "--run-id", run_id,
           "--kwargs-json", json.dumps(kw)]
    with open(log, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT,
                                start_new_session=True)
    write_status(status, {"pid": proc.pid})
    print(json.dumps({"event": "started", "slug": args.slug, "arm": args.arm, "run": run_id, "job": status,
                      "log": log, "pid": proc.pid, "overrides": overrides}), flush=True)
    t0 = time.time()
    code = proc.wait()
    ckpts = sorted(glob.glob(os.path.join(DATA, f"route_{run_id}_gen*.pt")),
                   key=lambda p: int(re.search(r"_gen(\d+)", p).group(1)))
    try:
        with open(status, encoding="utf-8") as f:
            st = json.load(f)
    except (OSError, ValueError):
        st = {}
    summary = {
        "event": "finished", "exit": code, "slug": args.slug, "arm": args.arm, "run": run_id,
        "minutes": round((time.time() - t0) / 60, 1), "job": status, "log": log, "overrides": overrides,
        "best_path": st.get("best_path"), "best_cases": st.get("best"), "final_path": ckpts[-1] if ckpts else None,
        "settings": kw,
    }
    if code != 0:
        with open(log, encoding="utf-8", errors="replace") as f:
            summary["log_tail"] = f.read()[-1500:]
    _record(args.slug, args.arm, summary)
    print(json.dumps(summary), flush=True)
    sys.exit(code)


def cmd_area(args) -> None:
    """Create or update a planned area in the Explorer (data/areas/<id>.json). The viewer works out its state
    from the jobs put in it: planned (none yet), training / evaluating (one is busy), or done."""
    os.makedirs(AREAS, exist_ok=True)
    path = os.path.join(AREAS, f"{args.id}.json")
    try:
        with open(path, encoding="utf-8") as f:
            area = json.load(f)
    except (OSError, ValueError):
        area = {"id": args.id, "created": time.time()}
    for k in ("question", "short", "branch_from", "answer", "answer_run"):
        v = getattr(args, k)
        if v is not None:
            area[k] = v
    if "question" not in area:
        raise SystemExit("a new area needs --question")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(area, f, indent=1)
    os.replace(tmp, path)
    print(json.dumps({"event": "area", **area}), flush=True)


def _record(slug: str, arm: str, summary: Dict[str, Any]) -> None:
    d = os.path.join(WHATIF, slug)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "arms.json")
    arms = {}
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            arms = json.load(f)
    arms[arm] = summary
    with open(path, "w", encoding="utf-8") as f:
        json.dump(arms, f, indent=2)


# ---------------------------------------------------------------- evals

def _category(label: str) -> str:
    if label == "held-out":
        return "heldout"
    if label.startswith("no "):
        return "ablations"
    if label.startswith("B radius"):
        return "bradius"
    if label.startswith("grid"):
        return "grid"
    if label == "noise & damage":
        return "robust"
    return "threshold" if label == "threshold" else "long"


def cmd_eval(args) -> None:
    from web_viewer import evals

    ckpt = os.path.abspath(args.checkpoint)
    m = re.match(r"route_([^_]+)_gen\d+", os.path.basename(ckpt))
    if not m:
        raise SystemExit("checkpoint name must look like route_<run>_gen<N>_*.pt")
    only = set(args.only.split(",")) if args.only else set(CATEGORIES)
    bad = only - set(CATEGORIES)
    if bad:
        raise SystemExit(f"unknown categories {sorted(bad)}; choose from {', '.join(CATEGORIES)}")
    steps = [s for s in evals.suite(m.group(1), ckpt) if _category(s[0]) in only]
    written, failed = [], []
    for i, (label, argv, out) in enumerate(steps, 1):
        if args.skip_existing and os.path.isfile(out):
            written.append(out)
            continue
        t0 = time.time()
        r = subprocess.run([sys.executable, "-u", *argv, "--json", out], cwd=ROOT,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        ok = r.returncode == 0
        (written if ok else failed).append(out)
        print(json.dumps({"step": i, "of": len(steps), "label": label, "ok": ok, "secs": round(time.time() - t0),
                          "file": os.path.basename(out), **({} if ok else {"tail": r.stdout[-800:]})}), flush=True)
    print(json.dumps({"event": "evals_done", "written": [os.path.basename(p) for p in written],
                      "failed": [os.path.basename(p) for p in failed]}), flush=True)


# ---------------------------------------------------------------- comparison

def _rows_for(ckpt: str) -> Dict[str, Dict[str, Any]]:
    from web_viewer import evals

    base = os.path.basename(ckpt)
    run, gen = re.match(r"route_([^_]+)_gen(\d+)", base).groups()
    out = {}
    for r in evals.list_evals(run):
        if r["gen"] == int(gen):
            out.setdefault(f"{r['section']} · {r['name']}", r)
    return out


def _ztest(p1: float, n1: int, p2: float, n2: int) -> Optional[float]:
    """Two-sided two-proportion z-test p-value."""
    if not n1 or not n2:
        return None
    pool = (p1 * n1 + p2 * n2) / (n1 + n2)
    se = math.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0 if p1 == p2 else 0.0
    z = (p2 - p1) / se
    return math.erfc(abs(z) / math.sqrt(2))


def cmd_compare(args) -> None:
    a, b = _rows_for(args.control), _rows_for(args.treatment)
    keys = [k for k in a if k in b]
    if not keys:
        raise SystemExit("no evaluation both checkpoints have; run `whatif.py eval` on both first")
    metric = args.metric
    lines = [f"| eval | control {metric} % | treatment {metric} % | Δ pts | p |", "|---|--:|--:|--:|--:|"]
    rows = []
    for k in keys:
        ca, cb = a[k].get(metric), b[k].get(metric)
        if not ca or not cb:
            continue
        # case10/case11 each use half the episodes.
        na, nb = a[k]["n"] or 0, b[k]["n"] or 0
        if metric in ("case10", "case11"):
            na, nb = na // 2, nb // 2
        p = _ztest(ca[0], na, cb[0], nb)
        d = (cb[0] - ca[0]) * 100
        star = " *" if p is not None and p < 0.05 else ""
        lines.append(f"| {k} | {ca[0]*100:.1f} [{ca[1]*100:.1f}–{ca[2]*100:.1f}] | "
                     f"{cb[0]*100:.1f} [{cb[1]*100:.1f}–{cb[2]*100:.1f}] | {d:+.1f} | "
                     f"{'—' if p is None else f'{p:.3g}'}{star} |")
        rows.append({"eval": k, "control": ca, "treatment": cb, "delta_pts": round(d, 2), "p": p,
                     "n_control": na, "n_treatment": nb})
    print("\n".join(lines))
    print("\n`[lo–hi]` = 95% Wilson interval · p = two-sided two-proportion z-test · * = p < 0.05 "
          "(not corrected for multiple comparisons)")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)


def cmd_knobs(_args) -> None:
    defaults = default_kwargs()
    for k, v in train_params().items():
        print(f"{k:24} {defaults.get(k, v)!r}" + ("" if k in defaults else "   (train_routing_job default)"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train one experiment arm (blocking)")
    t.add_argument("--slug", required=True, help="experiment name, e.g. fn-weight-4")
    t.add_argument("--arm", required=True, help="control / treatment / treatment-2 ...")
    t.add_argument("--set", action="append", default=[], help="key=value override for train_routing_job")
    t.add_argument("--model", help="warm-start checkpoint (seed_path)")
    t.add_argument("--run-id", help="4-hex run id; also fixes the training seed")
    t.add_argument("--area", help="the planned area (whatif.py area --id) this arm belongs to")
    t.set_defaults(fn=cmd_train)
    a = sub.add_parser("area", help="create / update a planned area in the viewer's Explorer")
    a.add_argument("--id", required=True, help="area id, usually the experiment slug")
    a.add_argument("--question", help="the question it asks, in plain words (the area's title)")
    a.add_argument("--short", help="a 2-4 word name")
    a.add_argument("--branch-from", dest="branch_from", help="run id the idea grows from (places it in the tree)")
    a.add_argument("--answer", help="one-sentence finding, once the experiment is written up")
    a.add_argument("--answer-run", dest="answer_run", help="the run whose score the area shows")
    a.set_defaults(fn=cmd_area)
    r = sub.add_parser("_run")
    r.add_argument("--status", required=True)
    r.add_argument("--run-id", required=True)
    r.add_argument("--kwargs-json", required=True)
    r.set_defaults(fn=cmd_run)
    e = sub.add_parser("eval", help="run eval suite categories on a checkpoint (blocking)")
    e.add_argument("checkpoint")
    e.add_argument("--only", help=f"comma list of: {', '.join(CATEGORIES)} (default all)")
    e.add_argument("--skip-existing", action="store_true")
    e.set_defaults(fn=cmd_eval)
    c = sub.add_parser("compare", help="markdown comparison of two checkpoints' evals")
    c.add_argument("--control", required=True)
    c.add_argument("--treatment", required=True)
    c.add_argument("--metric", default="cases", choices=("cases", "case10", "case11", "layouts"))
    c.add_argument("--json")
    c.set_defaults(fn=cmd_compare)
    k = sub.add_parser("knobs", help="list trainable settings and defaults")
    k.set_defaults(fn=cmd_knobs)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
