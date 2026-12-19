"""Score a checkpoint with training's own scoring (code/ on PYTHONPATH):
    python3 scripts/score.py <checkpoint> [--json out.json]"""
import argparse
import json
import os
import re
import sys

sys.path[0:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import replay  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("checkpoint")
ap.add_argument("--json", default=None)
a = ap.parse_args()
m = re.search(r"_([0-9.]+)\.pt$", a.checkpoint)
got = replay.fitness(a.checkpoint)
saved = float(m.group(1)) if m else None
print(f"{os.path.basename(a.checkpoint)}  replayed {got:.6f}  saved {saved}", flush=True)
if a.json:
    with open(a.json, "w") as f:
        json.dump({"checkpoint": os.path.abspath(a.checkpoint), "replayed": got, "saved": saved}, f)
