"""One training job of the switch (scripts/whatif.py starts it): train_routing_job with a job status file.

    python3 scripts/train_job.py --status data/jobs/<id>.json --run-id ab12 --kwargs-json '{...}'

Runs with the repository root as its working directory, so checkpoints land in data/.
"""
from __future__ import annotations

import argparse
import json
import os

from excitable_ca.routing import train_routing_job


def write_status(path: str, update: dict) -> None:
    """Merge into the job file, appending a history row (the viewer reads these files)."""
    data: dict = {}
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--kwargs-json", required=True)
    a = ap.parse_args()
    best = train_routing_job(**json.loads(a.kwargs_json), status_writer=lambda u: write_status(a.status, u),
                             save_dir="data", run_id=a.run_id)
    write_status(a.status, {"best_path": best})


if __name__ == "__main__":
    main()
