"""V2 wave switch (v13, frozen at 38d24db), and the two earlier transistors rebuilt on its code (v10, v12)."""
from __future__ import annotations

from sim_base import snapshot
from replay_router import RouterSim


def make(path, blob, dev, family):
    arch = (blob.get("spec") or {}).get("arch")
    mod = snapshot("v13_switch", "excitable_ca.routing")
    if arch == "config_plus_run_ca_sink_v13":
        return RouterSim(path, blob, dev, module=mod, family=family, cases="all")
    from replay_transistor_v10_v12 import make as make_old
    return make_old(path, blob, dev, family)
