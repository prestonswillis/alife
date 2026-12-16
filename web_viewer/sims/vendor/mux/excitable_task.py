"""Information-transfer measurement for the fixed excitable medium (no learning).

Task: the cathode should carry information about max(a, b) for two anode drives
a, b in [-0.6, +0.6]. Instead of regressing a value, we measure how much the
cathode's first pulse arrival time tells us about the binned max, and whether
that information needs both inputs (a computation) or just one (a relay).

Encoding: each anode drive sets a point-current amplitude
    amp = OFF + GAIN * x,
so larger inputs sit further above the firing threshold and arrive earlier.

Readout: first upward crossing of 0 at the cathode (the arrival tick), or
"silent" if the cathode never fires within the horizon.

Controls:
  * both inputs on              -> I(arrival; max)        (the medium's answer)
  * only A on (B silenced)      -> I(arrival; max)        (relay of a alone)
  * only B on (A silenced)      -> I(arrival; max)
  * both on, label = identity   -> I(arrival; [a > b])    (is ordering recoverable?)

Each trial starts from rest, so no state leaks between trials. In a
continuous run the cathode needs a gap of roughly the refractory period
between trials, which this measurement avoids by construction.
"""

import math
import random

import torch

from . import excitable as ex

SIZE = 40
CATHODE = (20, 20)
ANODE_A = (20, 12)
ANODE_B = (20, 28)
STIM_RADIUS = 2
STIM_TICKS = 1
HORIZON = 20
OFF = 0.2      # amplitude at x = 0; sits near the firing threshold for this patch
GAIN = 0.5     # amplitude per unit drive
DRIVE_RANGE = 0.6
MAX_BIN_WIDTH = 0.1
SILENT = -1

_cache = {}


def _amplitude(x):
    return OFF + GAIN * float(x)


def trial_arrival(a, b, use_a=True, use_b=True):
    """First cathode arrival tick for one trial, or SILENT if it never fires."""
    u, v = ex.rest_field(SIZE)
    stim = None
    if use_a:
        stim = ex.point_stimulus(SIZE, _amplitude(a), ANODE_A, radius=STIM_RADIUS)
    if use_b:
        sb = ex.point_stimulus(SIZE, _amplitude(b), ANODE_B, radius=STIM_RADIUS)
        stim = sb if stim is None else stim + sb
    prev = None
    for t in range(HORIZON):
        u, v = ex.step(u, v, stim if t < STIM_TICKS else None)
        val = float(u[CATHODE])
        if prev is not None and prev <= 0.0 < val:
            return t
        prev = val
    return SILENT


def _bin(value, lo, hi, width):
    k = math.floor((float(value) - lo) / width)
    return int(min(max(k, 0), int(round((hi - lo) / width)) - 1))


def max_bin(m):
    """Bin max(a, b) into fixed-width bins over [-DRIVE_RANGE, DRIVE_RANGE]."""
    return _bin(m, -DRIVE_RANGE, DRIVE_RANGE, MAX_BIN_WIDTH)


def sum_bin(a, b):
    """Same binning width for a + b, which spans twice the range."""
    return _bin(a + b, -2 * DRIVE_RANGE, 2 * DRIVE_RANGE, MAX_BIN_WIDTH)


def min_bin(a, b):
    return _bin(min(a, b), -DRIVE_RANGE, DRIVE_RANGE, MAX_BIN_WIDTH)


def mutual_information(xs, ys):
    """Plug-in mutual information in bits between two discrete sequences."""
    n = len(xs)
    if n == 0:
        return 0.0
    joint = {}
    px = {}
    py = {}
    for x, y in zip(xs, ys):
        joint[(x, y)] = joint.get((x, y), 0) + 1
        px[x] = px.get(x, 0) + 1
        py[y] = py.get(y, 0) + 1
    mi = 0.0
    for (x, y), c in joint.items():
        mi += (c / n) * math.log2((c * n) / (px[x] * py[y]))
    return mi


def _shuffled_baseline(xs, ys, rng, reps=20):
    """Average MI under random relabelling. Subtracting it removes finite-sample bias."""
    total = 0.0
    ys = list(ys)
    for _ in range(reps):
        rng.shuffle(ys)
        total += mutual_information(xs, ys)
    return total / reps


def sample_pairs(n, seed):
    rng = random.Random(seed)
    return [(rng.uniform(-DRIVE_RANGE, DRIVE_RANGE), rng.uniform(-DRIVE_RANGE, DRIVE_RANGE))
            for _ in range(n)]


def evaluate(n=400, seed=20241202):
    """Information the cathode carries about max(a, b) under each control.

    Single-input controls are averaged over A-only and B-only on the same pairs.
    Each one sees only one drive, and the layout is mirror-symmetric, so the
    average removes the sample's A/B marginal imbalance.
    """
    pairs = sample_pairs(n, seed)
    maxes = [max_bin(max(a, b)) for a, b in pairs]
    identity = [1 if a > b else 0 for a, b in pairs]

    both = [trial_arrival(a, b) for a, b in pairs]
    only_a = [trial_arrival(a, b, use_b=False) for a, b in pairs]
    only_b = [trial_arrival(a, b, use_a=False) for a, b in pairs]

    rng = random.Random(seed + 1)

    def corrected(arrivals, labels):
        return mutual_information(arrivals, labels) - _shuffled_baseline(arrivals, labels, rng)

    results = {
        "both": corrected(both, maxes),
        "only_a": corrected(only_a, maxes),
        "only_b": corrected(only_b, maxes),
        "identity_both": corrected(both, identity),
        "n": n,
    }
    results["single"] = 0.5 * (results["only_a"] + results["only_b"])
    # Same arrivals, different functions of the pair: separates max from sum and min.
    results["sum_both"] = corrected(both, [sum_bin(a, b) for a, b in pairs])
    results["min_both"] = corrected(both, [min_bin(a, b) for a, b in pairs])
    return results


if __name__ == "__main__":
    r = evaluate()
    print(f"Samples: {r['n']} trials, bias-corrected mutual information (bits)")
    print(f"  I(arrival; max)  both inputs    : {r['both']:.3f}")
    print(f"  I(arrival; max)  one input      : {r['single']:.3f}  (A {r['only_a']:.3f}, B {r['only_b']:.3f})")
    print(f"  I(arrival; a>b)  both inputs    : {r['identity_both']:.3f}")
    print(f"  I(arrival; a+b)  both inputs    : {r['sum_both']:.3f}")
    print(f"  I(arrival; min)  both inputs    : {r['min_both']:.3f}")
