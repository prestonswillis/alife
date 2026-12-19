"""How a checkpoint of this experiment plays: the replay adapter that played it in web_viewer/sims
(replay_router.py, copied with its imports pointed at this experiment's code). Change it freely: no other
experiment uses it."""
from sim_base import device
from replay_router import RouterSim


def make(path, blob, dev, family):
    from excitable_ca import routing  # this code version's own model and physics
    return RouterSim(path, blob, dev, module=routing, family=family, cases='active')


def build(path, blob, family, run):
    return make(path, blob, device(), family)
