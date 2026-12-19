#!/usr/bin/env python3
"""Score a WaveguideRouter checkpoint on a fresh held-out set never used for checkpoint selection.

Reports per-case accuracy with 95% Wilson intervals, the firing margin at the ports, and accuracy
binned by route length (A -> B -> P for case 10, A -> B -> S for case 11).

    python3 scripts/eval_fresh.py data/route_33da_gen2000_*.pt
    python3 scripts/eval_fresh.py CKPT --n 2048 --seed 777 --ablate-config --json out.json
"""
import argparse
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch

from excitable_ca.routing import (
    HELDOUT_SEED,
    routing_model_from_blob,
    sample_routing_batch,
    torus_manhattan,
)

ROUTE_BINS = ((0, 40), (41, 55), (56, 70), (71, 86))


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model, n: int, seed: int, grid_size: int, batch_size: int, device):
    bits, targets, pos, ports = sample_routing_batch(
        n, grid_size, seed=seed, device=device, layout="random",
        route_steps=model.route_steps, cases="active",
    )
    ok, peak_on, peak_off = [], [], []
    for s in range(0, bits.shape[0], batch_size):
        e = min(bits.shape[0], s + batch_size)
        out = model(bits[s:e], pos[s:e], port_positions=ports[s:e], grid_size=grid_size)
        tgt = targets[s:e]
        ok.append((out["active"] == tgt).all(dim=1).cpu())
        fire = tgt > 0.5
        peak_on.append(out["hard_peak"][fire].cpu())
        peak_off.append(out["hard_peak"][~fire].cpu())
    ok = torch.cat(ok)
    divert = (bits[:, 1] > 0.5).cpu()

    pos_c, ports_c = pos.cpu().tolist(), ports.cpu().tolist()
    route = []
    for i in range(len(pos_c)):
        a, b = tuple(pos_c[i][0]), tuple(pos_c[i][1])
        dest = tuple(ports_c[i][1] if divert[i] else ports_c[i][0])
        route.append(torus_manhattan(a, b, grid_size, grid_size) + torus_manhattan(b, dest, grid_size, grid_size))
    route = torch.tensor(route)

    def acc(mask):
        return wilson(int(ok[mask].sum()), int(mask.sum()))

    n_cases = 2
    layouts_ok = ok.view(-1, n_cases).all(dim=1)
    on, off = torch.cat(peak_on), torch.cat(peak_off)
    report = {
        "n_episodes": int(ok.numel()),
        "seed": seed,
        "cases": acc(torch.ones_like(ok)),
        "case10": acc(~divert),
        "case11": acc(divert),
        "layouts_solved": wilson(int(layouts_ok.sum()), int(layouts_ok.numel())),
        "peak_on": {"min": float(on.min()), "p05": float(on.quantile(0.05)), "median": float(on.median())},
        "peak_off": {"max": float(off.max()), "p95": float(off.quantile(0.95)), "median": float(off.median())},
        "by_route_length": {},
    }
    for lo, hi in ROUTE_BINS:
        in_bin = (route >= lo) & (route <= hi)
        report["by_route_length"][f"{lo}-{hi}"] = {
            "case10": acc(in_bin & ~divert) + (int((in_bin & ~divert).sum()),),
            "case11": acc(in_bin & divert) + (int((in_bin & divert).sum()),),
        }
    return report


def limit_b_spread(model, radius: int):
    """During the run, B's channel conducts only on cells within `radius` (torus Manhattan) of B."""
    forward = model.forward
    mask = {}

    def forward_with_mask(bits, positions, **kw):
        grid = kw.get("grid_size", 64)
        H, W = (grid, grid) if isinstance(grid, int) else grid
        b = positions[:, 1].to(next(model.parameters()).device)
        ys = torch.arange(H, device=b.device).view(1, H, 1)
        xs = torch.arange(W, device=b.device).view(1, 1, W)
        dy = (ys - b[:, 0].view(-1, 1, 1)).abs() % H
        dx = (xs - b[:, 1].view(-1, 1, 1)).abs() % W
        dist = torch.minimum(dy, H - dy) + torch.minimum(dx, W - dx)
        mask["b"] = (dist <= radius).float().view(-1, 1, 1, H, W)
        return forward(bits, positions, **kw)

    def tick_local_b(h, u, r, pulse, a_base, th_base):
        _, g_a, theta_a = model.field(h, a_base, th_base)
        g_b = (model.default_g * mask["b"]).expand_as(g_a)
        g = torch.cat([g_a, g_b], dim=1)
        th = torch.cat([theta_a, torch.full_like(theta_a, model.default_theta)], dim=1)
        u_next, r_next, drive = model.media.step_input_with_drive(u, r, g, th, pulse=pulse)
        return model.ca(h, u_next, stochastic_mask=False), u_next, r_next, drive[:, :1]

    model.forward = forward_with_mask
    model._tick = tick_local_b


def fmt(t):
    p, lo, hi = t[:3]
    return f"{p:.3f} [{lo:.3f}, {hi:.3f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--n", type=int, default=1024, help="episodes (layouts x 2 active cases); default 1024")
    ap.add_argument("--seed", type=int, default=777, help="layout seed; must differ from the training held-out seed")
    ap.add_argument("--grid-size", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--ablate-config", action="store_true",
                    help="zero the configuration CA's output layer (no learned imprint during warmup)")
    ap.add_argument("--ablate-run", action="store_true",
                    help="zero the run CA's output layer (A's field stays at the configured baseline)")
    ap.add_argument("--ablate-b", action="store_true",
                    help="drop B's run pulse (B still shown as a configuration beacon)")
    ap.add_argument("--ablate-b-spread", action="store_true",
                    help="B's channel gets g = 0 during the run: B is held at its source cells but never spreads")
    ap.add_argument("--ablate-run-g", action="store_true",
                    help="zero the run g_head weights: the run CA cannot change A's conductance")
    ap.add_argument("--ablate-run-theta", action="store_true",
                    help="zero the run theta_head weights: the run CA cannot change A's threshold")
    ap.add_argument("--ablate-cfg-theta", action="store_true",
                    help="zero the cfg_theta_head weights: A's baseline threshold is flat (bias only)")
    ap.add_argument("--b-spread-radius", type=int, default=None,
                    help="B's channel conducts only within this torus Manhattan distance of B during the run")
    ap.add_argument("--json", type=str, default=None, help="also write the report to this path")
    ap.add_argument("--device", type=str, default=None, help="cpu / mps / cuda (default: best available)")
    args = ap.parse_args()

    if args.seed == HELDOUT_SEED:
        sys.exit(f"--seed {args.seed} is the training held-out seed; pick a fresh one")
    if args.n % 2:
        sys.exit("--n must be even (each layout runs both active cases)")

    device = torch.device(args.device) if args.device else pick_device()
    blob = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = routing_model_from_blob(blob, device=device)
    with torch.no_grad():
        for on, name in ((args.ablate_config, "config_ca"), (args.ablate_run, "ca")):
            ca = getattr(model, name, None)  # absent in the medium-free ablation models
            if on and ca is not None:
                ca.mlp2.weight.zero_()
                if ca.mlp2.bias is not None:
                    ca.mlp2.bias.zero_()
    if args.ablate_b:
        encode = model.encode_inputs

        def encode_without_b(*a, **kw):
            pulse = encode(*a, **kw).clone()
            pulse[:, 1] = 0.0
            return pulse

        model.encode_inputs = encode_without_b
    with torch.no_grad():
        if args.ablate_run_g:
            model.g_head.weight.zero_()
            if model.g_head.bias is not None:
                model.g_head.bias.zero_()
        if args.ablate_run_theta:
            # v16 omits run θ_head; ablation is a no-op (baseline θ only).
            head = getattr(model, "theta_head", None)
            if head is not None:
                head.weight.zero_()
                if head.bias is not None:
                    head.bias.zero_()
        if args.ablate_cfg_theta:
            model.cfg_theta_head.weight.zero_()
            if model.cfg_theta_head.bias is not None:
                model.cfg_theta_head.bias.zero_()
    if args.b_spread_radius is not None:
        limit_b_spread(model, args.b_spread_radius)
    if args.ablate_b_spread:
        tick = model._tick

        def tick_without_b_spread(*a, **kw):
            saved, model.default_g = model.default_g, 0.0
            try:
                return tick(*a, **kw)
            finally:
                model.default_g = saved

        model._tick = tick_without_b_spread

    r = evaluate(model, args.n, args.seed, args.grid_size, args.batch_size, device)
    r["checkpoint"] = os.path.abspath(args.checkpoint)
    for key in ("ablate_config", "ablate_run", "ablate_b", "ablate_b_spread", "ablate_run_g", "ablate_run_theta",
                "ablate_cfg_theta"):
        r[key] = bool(getattr(args, key))
    r["b_spread_radius"] = args.b_spread_radius

    tags = [name for on, name in ((args.ablate_config, "config CA ablated"),
                                  (args.ablate_run, "run CA ablated"),
                                  (args.ablate_b, "B pulse dropped"),
                                  (args.ablate_b_spread, "B spread blocked"),
                                  (args.ablate_run_g, "run g changes off"),
                                  (args.ablate_run_theta, "run theta changes off"),
                                  (args.ablate_cfg_theta, "baseline theta flat"),
                                  (args.b_spread_radius is not None, f"B spread radius {args.b_spread_radius}")) if on]
    print(f"{os.path.basename(args.checkpoint)}  seed={args.seed}  episodes={r['n_episodes']}"
          + (f"  [{', '.join(tags)}]" if tags else ""))
    print(f"  cases fully right : {fmt(r['cases'])}")
    print(f"  case 10 (pass)    : {fmt(r['case10'])}")
    print(f"  case 11 (divert)  : {fmt(r['case11'])}")
    print(f"  layouts solved    : {fmt(r['layouts_solved'])}")
    on, off = r["peak_on"], r["peak_off"]
    print(f"  correct-port peak : min {on['min']:.3f}  5th pct {on['p05']:.3f}  median {on['median']:.3f}")
    print(f"  wrong-port peak   : max {off['max']:.3f}  95th pct {off['p95']:.3f}  median {off['median']:.3f}")
    print("  by route length (ticks at 1 cell/tick):")
    def cell(c):
        return f"{c[0]:.3f}" if c[3] else "  —  "

    for name, row in r["by_route_length"].items():
        c10, c11 = row["case10"], row["case11"]
        print(f"    {name:>6}: case 10 {cell(c10)} (n={c10[3]:4d})   case 11 {cell(c11)} (n={c11[3]:4d})")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(r, f, indent=2)
        print(f"  wrote {args.json}")


if __name__ == "__main__":
    main()
