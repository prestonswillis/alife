# kit — code every experiment shares

What lets the viewer play, draw and describe a run, identical for every experiment: each experiment's process
(and each script lab.command launches) has `lab/kit/` on its import path after the experiment's own folder and
its code version, so an experiment can still replace a module by keeping its own copy.

| module | what |
|---|---|
| `sim_base.py` | the sim, case and marker types every replay uses; device; which code version this process runs |
| `declare.py` | what the viewer shows around a sim: toolbar, episode charts, each tick's values |
| `replay_router.py`, `replay_organism.py` | the replay adapters for waveguide-router and organism checkpoints |
| `run_info.py` | a run's Explorer tags and Configuration pane (`run_facts`, `run_config` call it) |
| `replay_eval.py` | the "replay every case" evaluation (`kit/replay_eval.py` in an eval_suite step) |

Never the code that trained a run: that stays frozen per experiment in `code/` or `versions/`. A change here
changes every experiment at once, so it goes through `scripts/stage.py` like the viewer.
