"""How a checkpoint of this experiment plays: the replay adapter that played it in web_viewer/sims
(replay_legacy_switch.py, copied with its imports pointed at this experiment's code). Change it freely: no other
experiment uses it."""
from sim_base import device
from replay_legacy_switch import make as make


def build(path, blob, family, run):
    return make(path, blob, device(), family)
