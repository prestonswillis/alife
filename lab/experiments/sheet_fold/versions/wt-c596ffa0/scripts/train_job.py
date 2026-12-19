"""One training job (scripts/whatif.py, the viewer): python3 code/scripts/train_job.py --status S --run-id R --kwargs-json J
Runs from the repo root, so checkpoints go to data/."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sheet_fold.train import DEFAULTS, train  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--status", required=True)
ap.add_argument("--run-id", required=True)
ap.add_argument("--kwargs-json", default="{}")
a = ap.parse_args()
kw = {k: v for k, v in json.loads(a.kwargs_json).items() if k in DEFAULTS}
train(a.run_id, a.status, "data", **kw)
