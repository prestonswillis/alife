"""Play every case of a checkpoint to its end with this experiment's own code; record the model's verdicts.
    python3 scripts/replay_eval.py <checkpoint> [--json out.json]     (code/ on PYTHONPATH)"""
import argparse
import json
import os
import re
import sys

sys.path[0:0] = [os.environ["LAB_EXP"]]  # the experiment to replay (lab.command sets it; this file is shared, in lab/kit/)
import experiment  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("checkpoint")
ap.add_argument("--json", default=None)
a = ap.parse_args()
sim = experiment.open_sim(a.checkpoint)
cases = []
for v in experiment.views(sim):
    sim.reset(v.get("case"), v.get("layout"), v.get("seed"))
    while not sim.done():
        sim.step(8)
    out = sim.outcome() or {}
    label = next((c.label for c in sim.cases() if c.id == v.get("case")), "")
    cases.append({"id": v.get("case"), "label": label, "layout": v.get("layout"), "seed": v.get("seed"),
                  "correct": out.get("correct"), "outcome": out})
    print(f"case {v.get('case')}: {out.get('correct')}", flush=True)
report = {"checkpoint": os.path.abspath(a.checkpoint), "cases": cases}
fit = getattr(getattr(sim, "sim", sim), "fitness", None)
if callable(fit):
    report["fitness"] = float(fit())
    m = re.search(r"_(-?[0-9.]+?)(?:_cov[0-9.]+)?\.pt$", a.checkpoint)
    report["saved"] = float(m.group(1)) if m else None
    print(f"score {report['fitness']:.4f} (saved {report['saved']})", flush=True)
if a.json:
    with open(a.json, "w") as f:
        json.dump(report, f)
