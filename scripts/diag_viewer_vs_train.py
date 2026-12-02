#!/usr/bin/env python3
"""Compare one checkpoint's deposits under training-style vs viewer-style setup."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import main as M

CKPT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    ROOT, "data", "cnn_es_16a1_gen2_11.350151.pt"
)
MAX_TIME = 200


def run(cnn, world, pad, freeze):
    sim = M.Simulation(enable_debug=False, world_size=world)
    om = sim.organism_manager
    om.cargo_cnn = cnn
    om.freeze_orbit = freeze
    if pad is not None:
        M._set_orbit_pad(om, pad)
    first = None
    for t in range(MAX_TIME):
        before = int(om.deposits)
        sim.update_simulation()
        if first is None and int(om.deposits) > before:
            first = t + 1
            if freeze:
                break
    return int(om.deposits), first, tuple(om.dest_xy), tuple(om.source_xy)


def main():
    cnn = M.load_cnn_checkpoint(CKPT)
    cnn.eval()
    print("ckpt:", os.path.basename(CKPT))
    print("train-style (freeze, world 24):")
    for pad in (0, 2):
        d, first, dest, src = run(cnn, M.TRAIN_WORLD_SIZE, pad, True)
        print(f"  pad {pad}: deps={d} first_deposit_tick={first} dest={dest} source={src}")
    print("viewer-style (no freeze, world %d, default pad):" % M.WORLD_SIZE)
    d, first, dest, src = run(cnn, M.WORLD_SIZE, None, False)
    print(f"  deps={d} first_deposit_tick={first} dest={dest} source={src}")


if __name__ == "__main__":
    main()
