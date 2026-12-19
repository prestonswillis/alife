#!/usr/bin/env python3
"""Robustness checks on a WaveguideRouter checkpoint, on the same fresh layouts as eval_fresh.py.

  threshold : score one run at a range of firing thresholds (is accuracy tied to the 0.05 line?)
  long      : run past the trained window and score each later window on its own
              (does the correct port keep firing and the wrong one stay silent?)

    python3 scripts/eval_generalize.py CKPT threshold
    python3 scripts/eval_generalize.py CKPT long --run-ticks 384 --window 96
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import torch

from eval_fresh import fmt, pick_device, wilson
from excitable_ca.routing import (
    HELDOUT_SEED,
    crop_port,
    routing_model_from_blob,
    sample_routing_batch,
    split_ports,
)

THRESHOLDS = (0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20)


@torch.no_grad()
def port_traces(model, n, seed, grid_size, batch_size, device, run_ticks):
    """Per-tick max of A's potential in the 3x3 windows at P and S: (N, T, 2), plus targets (N, 2)
    and the divert flag (N,)."""
    bits, targets, pos, ports = sample_routing_batch(
        n, grid_size, seed=seed, device=device, layout="random",
        route_steps=model.route_steps, cases="active",
    )
    traces = []
    for s in range(0, bits.shape[0], batch_size):
        e = min(bits.shape[0], s + batch_size)
        out = model(bits[s:e], pos[s:e], port_positions=ports[s:e], grid_size=grid_size, route_steps=run_ticks)
        p_port, s_port = split_ports(ports[s:e], (grid_size, grid_size))
        per_port = [crop_port(out["u_trace"], port).amax(dim=(2, 3, 4)) for port in (p_port, s_port)]
        traces.append(torch.stack(per_port, dim=-1).cpu())
    return torch.cat(traces), targets.cpu(), (bits[:, 1] > 0.5).cpu()


def score(peaks, targets, divert, threshold):
    ok = ((peaks >= threshold).float() == targets).all(dim=1)
    layouts = ok.view(-1, 2).all(dim=1)
    acc = lambda m: wilson(int(ok[m].sum()), int(m.sum()))
    return {
        "cases": acc(torch.ones_like(ok)),
        "case10": acc(~divert),
        "case11": acc(divert),
        "layouts_solved": wilson(int(layouts.sum()), int(layouts.numel())),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("mode", choices=("threshold", "long"))
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--grid-size", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--run-ticks", type=int, default=384, help="long mode: total run ticks")
    ap.add_argument("--window", type=int, default=96, help="long mode: width of each scored window")
    ap.add_argument("--json", type=str, default=None)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    if args.seed == HELDOUT_SEED:
        sys.exit(f"--seed {args.seed} is the training held-out seed; pick a fresh one")

    device = torch.device(args.device) if args.device else pick_device()
    blob = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = routing_model_from_blob(blob, device=device)
    thr = model.event_threshold
    run_ticks = model.route_steps if args.mode == "threshold" else args.run_ticks

    traces, targets, divert = port_traces(model, args.n, args.seed, args.grid_size, args.batch_size, device, run_ticks)
    report = {"checkpoint": os.path.abspath(args.checkpoint), "seed": args.seed, "n_episodes": int(targets.shape[0]),
              "mode": args.mode, "trained_threshold": thr}
    print(f"{os.path.basename(args.checkpoint)}  seed={args.seed}  episodes={targets.shape[0]}  mode={args.mode}")

    if args.mode == "threshold":
        peaks = traces.amax(dim=1)
        report["by_threshold"] = {}
        for t in THRESHOLDS:
            r = score(peaks, targets, divert, t)
            report["by_threshold"][f"{t:g}"] = r
            mark = "  <- trained" if abs(t - thr) < 1e-9 else ""
            print(f"  threshold {t:<6g}: cases {fmt(r['cases'])}  case 10 {r['case10'][0]:.3f}  "
                  f"case 11 {r['case11'][0]:.3f}  layouts {r['layouts_solved'][0]:.3f}{mark}")
    else:
        report["run_ticks"], report["window"], report["by_window"] = run_ticks, args.window, {}
        for t0 in range(0, run_ticks, args.window):
            t1 = min(run_ticks, t0 + args.window)
            r = score(traces[:, t0:t1].amax(dim=1), targets, divert, thr)
            last = score(traces[:, t1 - 1], targets, divert, thr)
            r["at_last_tick"] = last["cases"]
            report["by_window"][f"{t0}-{t1}"] = r
            tag = "  <- trained window" if t1 <= model.route_steps else ""
            print(f"  ticks {t0:>3}-{t1:<3}: cases {fmt(r['cases'])}  case 10 {r['case10'][0]:.3f}  "
                  f"case 11 {r['case11'][0]:.3f}  | at tick {t1}: {last['cases'][0]:.3f}{tag}")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=2)
        print(f"  wrote {args.json}")


if __name__ == "__main__":
    main()
