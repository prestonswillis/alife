#!/usr/bin/env python3
"""Experiment helper for the /whatif skill: train arms, run evals, compare them.

Generic: it knows nothing about any model. The experiment that takes new runs (lab/experiments/<id> with
"new_runs": true in its experiment.json, or --experiment) says, through its experiment.py, which settings an arm
can change (whatif_knobs, whatif_defaults), how one arm trains (whatif_job) and which experiment replays the run
(whatif_replay). Each launch freezes that experiment's src/ as a code version first (lab/freeze.py), and the arm
trains with exactly that frozen code; the job file records the experiment and version, so the viewer replays it.

    # Train one arm (blocks until done; prints a JSON summary). Any setting from `knobs` can be set.
    python3 scripts/whatif.py train --slug fn-weight --arm treatment --set fn_weight=4 --set steps=300

    # Run part or all of the eval suite on a checkpoint (blocks; prints the files written).
    python3 scripts/whatif.py eval data/route_ab12_gen300_*.pt --only heldout,ablations

    # Compare two checkpoints' saved evals (markdown table, two-proportion z-tests).
    python3 scripts/whatif.py compare --control CKPT_A --treatment CKPT_B

    # List the settings an arm can change, with their defaults.
    python3 scripts/whatif.py knobs

Every arm is a normal training job: it writes data/jobs/<id>.json + .log, so it shows under LIVE in the
web viewer, and its checkpoints land in data/ like any other run's.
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
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lab"))
from lab import host as lab  # noqa: E402
DATA = os.path.join(ROOT, "data")
JOBS = os.path.join(DATA, "jobs")
AREAS = os.path.join(DATA, "areas")  # planned areas the viewer's Explorer draws (one JSON per idea)
WHATIF = os.path.join(DATA, "whatif")

# eval categories --only accepts: matched against the experiment's eval_suite labels
CATEGORIES = ("heldout", "ablations", "bradius", "grid", "robust", "threshold", "long")


def experiment(args) -> str:
    eid = getattr(args, "experiment", None) or lab.new_runs_experiment()
    if not eid or eid not in lab.experiments():
        raise SystemExit("no experiment to train with: pass --experiment, or mark one \"new_runs\": true")
    for fn in ("whatif_knobs", "whatif_defaults", "whatif_job", "whatif_replay"):
        if not lab.has(eid, fn):
            raise SystemExit(f"experiment {eid} has no {fn}() in its experiment.py, so whatif can't train it")
    return eid


# ---------------------------------------------------------------- training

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


def cmd_train(args) -> None:
    eid = experiment(args)
    knobs = lab.call(eid, "whatif_knobs")
    overrides = parse_set(args.set)
    unknown = sorted(set(overrides) - set(knobs) - {"seed_path"})
    if unknown:
        raise SystemExit(f"unknown setting(s): {', '.join(unknown)}  (see: whatif.py knobs)")
    kw = {**lab.call(eid, "whatif_defaults"), **overrides}
    if args.model:
        kw["seed_path"] = os.path.abspath(args.model)
    run_id = args.run_id or uuid.uuid4().hex[:4]  # the run id is also the training seed (int(run_id, 16))
    if lab.checkpoints(run_id):
        raise SystemExit(f"run id {run_id} already has checkpoints; pick another")
    os.makedirs(JOBS, exist_ok=True)
    job_id = uuid.uuid4().hex[:8]
    status = os.path.join(JOBS, f"{job_id}.json")
    log = os.path.join(JOBS, f"{job_id}.log")
    import freeze  # lab/freeze.py
    replay = lab.call(eid, "whatif_replay", kw=kw)
    version = freeze.freeze_src(eid, into=replay)  # the arm trains with this frozen code, and replays with it
    spec = lab.call(eid, "whatif_job", kw=kw, status=status, run_id=run_id)
    write_status(status, {
        "run": run_id, "created": time.time(), "status": "starting", "gen": 0, "total": int(kw.get("steps") or 0), "best": 0.0, "hist": [],
        **(spec.get("job") or {}),
        "notes": f"whatif {args.slug} · {args.arm}",
        "whatif": {"slug": args.slug, "arm": args.arm, "overrides": overrides},
        **({"area": args.area} if args.area else {}),
        "experiment": replay, "version": version,
    })
    c = lab.command(replay, spec, version)
    with open(log, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(c["argv"], cwd=c["cwd"], env=c["env"], stdin=subprocess.DEVNULL, stdout=lf,
                                stderr=subprocess.STDOUT, start_new_session=True)
    write_status(status, {"pid": proc.pid})
    print(json.dumps({"event": "started", "slug": args.slug, "arm": args.arm, "run": run_id, "job": status,
                      "log": log, "pid": proc.pid, "overrides": overrides, "replay": f"{replay}@{version}"}),
          flush=True)
    if args.stall_solved is None:  # the experiment knows what a solved score looks like for its own score
        args.stall_solved = float(spec.get("stall_solved") or 0.99)
    t0 = time.time()
    code, stall = _wait(proc, status, args, int(spec.get("stall_from") or 0))
    ckpts = sorted(lab.checkpoints(run_id), key=lambda p: int(re.search(r"_gen(\d+)", p).group(1)))
    try:
        with open(status, encoding="utf-8") as f:
            st = json.load(f)
    except (OSError, ValueError):
        st = {}
    if stall:  # stopped here: the job file says so, for the viewer and for `whatif.py eval`
        write_status(status, {"status": "stalled", "stall": stall})
        st = {**st, "status": "stalled", "stall": stall}
    summary = {
        "event": "stalled" if stall else "finished", "exit": code, "slug": args.slug, "arm": args.arm, "run": run_id,
        "minutes": round((time.time() - t0) / 60, 1), "job": status, "log": log, "overrides": overrides,
        "best_path": st.get("best_path"), "best_cases": st.get("best"), "final_path": ckpts[-1] if ckpts else None,
        "settings": kw,
        **({"stall": stall} if stall else {}),
    }
    if code != 0 and not stall:
        with open(log, encoding="utf-8", errors="replace") as f:
            summary["log_tail"] = f.read()[-1500:]
    _record(args.slug, args.arm, summary)
    print(json.dumps(summary), flush=True)
    sys.exit(STALLED_EXIT if stall else code)


# ---------------------------------------------------------------- stalled runs

STALLED_EXIT = 3  # `train` exits with this when it stopped a stalled arm


def _stalled(st: Dict[str, Any], quiet: float, gap: float, args, start: int = 0) -> Optional[Dict[str, Any]]:
    """Why this job counts as stalled now, or None. Uses only what every job file has: when it last changed, and
    history rows that start [step, score]. The score is judged only from step `start` on (the experiment's
    whatif_job says until when its score isn't expected to move)."""
    rows = [(int(r[0]), float(r[1])) for r in st.get("hist") or [] if isinstance(r, (list, tuple)) and len(r) >= 2]
    hung = max(args.stall_minutes * 60, 10 * gap)  # gap: the job's typical seconds between progress writes
    if quiet > hung:
        return {"reason": "hung", "detail": f"no progress written for {quiet / 60:.0f} min",
                "step": rows[-1][0] if rows else st.get("gen"), "best": max((v for _, v in rows), default=None)}
    rows = [r for r in rows if r[0] >= start]  # the score only counts once it is expected to move
    if len(rows) < 3:
        return None
    total = int(st.get("total") or 0)
    window = max(args.stall_steps, int(0.2 * total))
    now = rows[-1][0]
    before = [v for k, v in rows if k <= now - window]
    recent = [v for k, v in rows if k > now - window]
    if not before or not recent:
        return None  # not enough history yet to judge a whole window
    best_before, best_recent = max(before), max(recent)
    if max(best_before, best_recent) >= args.stall_solved:
        return None  # solved and holding: converged, not stalled
    if best_recent < best_before + args.stall_delta:
        return {"reason": "no learning",
                "detail": f"best score {best_recent:.3f} over the last {window} steps vs {best_before:.3f} before "
                          f"(needs +{args.stall_delta:g})", "step": now, "best": max(best_before, best_recent)}
    return None


def _stop(proc: subprocess.Popen) -> None:
    """SIGTERM the job's process group (it runs in its own session), then SIGKILL if it lingers."""
    import signal
    for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
        if proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            proc.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            continue


def _wait(proc: subprocess.Popen, status: str, args, start: int = 0) -> Tuple[int, Optional[Dict[str, Any]]]:
    """Wait for the job; stop it if it stalls (unless --no-stall-stop). Returns (exit code, why it was stopped)."""
    seen: List[float] = []  # when the job file changed, as watched here
    while True:
        try:
            return proc.wait(timeout=30), None
        except subprocess.TimeoutExpired:
            pass
        if args.no_stall_stop:
            continue
        try:
            m = os.path.getmtime(status)
            with open(status, encoding="utf-8") as f:
                st = json.load(f)
        except (OSError, ValueError):
            continue
        if not seen or m != seen[-1]:
            seen.append(m)
        gaps = sorted(b - a for a, b in zip(seen, seen[1:]))
        why = _stalled(st, time.time() - m, gaps[len(gaps) // 2] if gaps else 0.0, args, start)
        if why:
            print(json.dumps({"event": "stalling", **why}), flush=True)
            _stop(proc)
            return proc.wait(), why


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


def _stalled_job(run: str) -> Optional[Dict[str, Any]]:
    """The stall record of the run's job, if whatif stopped it as stalled."""
    for p in glob.glob(os.path.join(JOBS, "*.json")):
        try:
            with open(p, encoding="utf-8") as f:
                j = json.load(f)
        except (OSError, ValueError):
            continue
        if isinstance(j, dict) and j.get("run") == run and j.get("status") == "stalled":
            return j.get("stall") or {"reason": "stalled", "detail": ""}
    return None


def cmd_eval(args) -> None:
    ckpt = os.path.abspath(args.checkpoint)
    run = lab.run_of(ckpt)
    eid = lab.owner_of_run(run) if run else None
    if not eid:
        raise SystemExit("no experiment owns this checkpoint's run, so it has no evaluations")
    stalled = _stalled_job(run)
    if stalled and not args.force:
        raise SystemExit(f"run {run} was stopped as stalled ({stalled.get('reason')}: {stalled.get('detail')}); "
                         "its checkpoints aren't evaluated (pass --force to evaluate anyway)")
    only = set(args.only.split(",")) if args.only else set(CATEGORIES)
    bad = only - set(CATEGORIES)
    if bad:
        raise SystemExit(f"unknown categories {sorted(bad)}; choose from {', '.join(CATEGORIES)}")
    version = lab.version_of(eid, run)
    steps = [st for st in lab.call(eid, "eval_suite", version=version, ckpt=ckpt, run=run, data=DATA)
             if _category(st["label"]) in only]
    written, failed = [], []
    for i, st in enumerate(steps, 1):
        out = st["out"]
        if args.skip_existing and os.path.isfile(out):
            written.append(out)
            continue
        t0 = time.time()
        c = lab.command(eid, st, version)
        r = subprocess.run(c["argv"], cwd=c["cwd"], env=c["env"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True)
        ok = r.returncode == 0
        (written if ok else failed).append(out)
        print(json.dumps({"step": i, "of": len(steps), "label": st["label"], "ok": ok,
                          "secs": round(time.time() - t0), "file": os.path.basename(out),
                          **({} if ok else {"tail": r.stdout[-800:]})}), flush=True)
    print(json.dumps({"event": "evals_done", "written": [os.path.basename(p) for p in written],
                      "failed": [os.path.basename(p) for p in failed]}), flush=True)


# ---------------------------------------------------------------- comparison

def _rows_for(ckpt: str) -> Dict[str, Dict[str, Any]]:
    from web_viewer import evals

    m = lab.CKPT_NAME.match(os.path.basename(ckpt))
    if not m:
        raise SystemExit(f"not a checkpoint name: {os.path.basename(ckpt)}")
    run, gen = m.group(1), m.group(2)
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


def cmd_knobs(args) -> None:
    eid = experiment(args)
    print(f"# settings of {eid} (lab/experiments/{eid}/experiment.py whatif_knobs)")
    for k, (v, where) in lab.call(eid, "whatif_knobs").items():
        print(f"{k:24} {v!r}   ({where})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train one experiment arm (blocking)")
    t.add_argument("--slug", required=True, help="experiment name, e.g. fn-weight-4")
    t.add_argument("--arm", required=True, help="control / treatment / treatment-2 ...")
    t.add_argument("--set", action="append", default=[], help="key=value override of one of the knobs")
    t.add_argument("--experiment", help="which experiment's code trains it (default: the one taking new runs)")
    t.add_argument("--stall-steps", type=int, default=300,
                   help="stop when the best score hasn't risen for this many steps (or 20%% of the run, if more)")
    t.add_argument("--stall-delta", type=float, default=0.02, help="how much it must rise in that window")
    t.add_argument("--stall-minutes", type=float, default=20.0,
                   help="stop when the job writes no progress for this long (or 10x its usual gap, if more)")
    t.add_argument("--stall-solved", type=float, default=None,
                   help="a score this high counts as solved, not stalled (default: the experiment's whatif_job "
                        "stall_solved, else 0.99)")
    t.add_argument("--no-stall-stop", action="store_true", help="never stop the arm early")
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
    e = sub.add_parser("eval", help="run eval suite categories on a checkpoint (blocking)")
    e.add_argument("checkpoint")
    e.add_argument("--only", help=f"comma list of: {', '.join(CATEGORIES)} (default all)")
    e.add_argument("--skip-existing", action="store_true")
    e.add_argument("--force", action="store_true", help="evaluate even a run whatif stopped as stalled")
    e.set_defaults(fn=cmd_eval)
    c = sub.add_parser("compare", help="markdown comparison of two checkpoints' evals")
    c.add_argument("--control", required=True)
    c.add_argument("--treatment", required=True)
    c.add_argument("--metric", default="cases", choices=("cases", "case10", "case11", "layouts"))
    c.add_argument("--json")
    c.set_defaults(fn=cmd_compare)
    k = sub.add_parser("knobs", help="list trainable settings and defaults")
    k.add_argument("--experiment", help="default: the one taking new runs")
    k.set_defaults(fn=cmd_knobs)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
