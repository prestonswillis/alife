# Experiments

Each folder in `experiments/` is one experiment: one Explorer area, and everything its runs need. That
covers model, physics, objective, training, evals, how a run plays and how it is drawn. Experiments never
import each other or the viewer. Each runs in its own process, with its own folder and `code/` first on the
import path, so editing one experiment can't change another. After them comes `lab/kit/`: the viewer-side
modules every experiment shares (sim types, toolbar declarations, replay adapters, run tags and settings,
the replay eval; see `kit/README.md`). An experiment that needs a different one keeps its own copy, which wins.

```
experiments/<id>/
  experiment.json   what the Explorer shows and which runs belong here (no code)
  experiment.py     the entry points below, the only thing shared code calls
  code/             the commit that trained its runs, byte for byte: only the files its entry points import
                    (FROZEN.txt names the commit, each file's hash and the files it left out)
  versions/<v>/     instead of code/, when its runs were trained by different commits: one folder each,
                    and each run's "version" in experiment.json says which (one process per version)
  replay.py         how a checkpoint plays: cases, layouts, stepping, verdict (often via kit/replay_router.py
                    or kit/replay_organism.py)
  render.py         how a frame is drawn
  panels.py         its training panel and evaluations
  scripts/          its own tools (evals, scoring), when code/ has none or needs a fix
  runs/             where its training runs by default (its own data/)
  worker.log        what its process printed
```

## experiment.json

| key | meaning |
|---|---|
| `family` | the area: the `family` line its runs' notes carry |
| `head`, `question`, `answer`, `answer_run` | the area's name, question and answer, and the run behind the answer |
| `tags` | optional: the area's design tags (otherwise they come from its top run) |
| `runs` | run id → facts about that run (`best`, `fresh`, `layout`, ...). A checkpoint whose run is listed here plays through this experiment |
| `code` | which commit `code/` is |
| `versions` | version → `{source, covers}`: where its code came from, and which old snapshot ids it stands for |
| `train` | how its code trains: `argv` (paths under `code/` are the run's version), the options it takes (`flags`), `data` |

## experiment.py

```python
open_sim(ckpt) -> sim             # sim.info, sim.cases(), sim.case, sim.tick, sim.past_end,
                                  # sim.reset(case, layout, seed), sim.step(n), sim.done(),
                                  # sim.frame(layers) -> (rgba HxWx4 uint8, meta), sim.outcome(),
                                  # sim.control(id, value)
views(sim) -> [{"case", "layout", "seed"}]   # the thumbnail's cases; the viewer opens on the first
train_command(opts) -> {"argv": [path in this folder, args...], "env": {}, "data": "shared"?}
eval_command(ckpt, opts) -> {"argv": [...], "env": {}, "data": "shared"?}
train_panel(status, log) -> {"stats", "verdict", "charts"}     # the Training tab, read from its own job files
eval_suite(ckpt, run, data) -> [{"label", "section", "argv", "out", "data"}]   # the Evaluations ▶ button
eval_rows(run, files) -> {"sections", "columns", "rows"}       # the Evaluations table, from its own result files
```

The viewer draws what the experiment declares, and nothing else:

| where | what the experiment gives |
|---|---|
| `sim.info["controls"]` | `[{id, label, key, button, title}]`: keys (and buttons unless `button` is false) that call `sim.control(id)` |
| `sim.info["episode_charts"]` | `[{label, min, max, series: [{key, label, color, fill}]}]`, plotted from each tick's `meta["series"]` |
| `sim.info["layer_defs"]` | `[{key, label, hotkey, title}]`: the overlay buttons and their keys (`sim.frame(layers)` gets `{key: on}`) |
| `sim.info["controls"]` with `icon` | a toolbar button with that icon. The generic ones: `layout:random` (N), `layout:fixed` (F), `weights:random` / `weights:trained` (random weights from this experiment's own network code, and back) |
| `sim.info["cases"]`, `["layouts"]` | the cases and layouts it plays |
| `meta["series"]` | this tick's values, recorded every tick (the Episode charts) |
| `meta["score"]` | this case's live score, 0 to 1, in the episode list (null: none) |
| `train_panel` charts | `[{label, x, min, max, series: [{label, color, fill, data}]}]` |
| `eval_rows` cells | `[value, ci_low, ci_high]` (shown as %) or `{"text", "tip"}` |

`meta` also carries what the canvas needs: `tick`, `ticks`, `case`, `layout`, `markers`, `threshold`, `err`, `readouts`, `inputs`.
An experiment process restarts by itself when any of its .py or .json files change; the viewer reopens its
sim there, on the same case.
Training and evals run with `PYTHONPATH` set to `code/` only.

They run in the experiment's `runs/` folder unless the experiment says `"data": "shared"`. Only say that
when the code is known not to delete or rewrite anything under `data/`: the Dec 2025 organism code deletes
`data/cnn_*.pt` when it starts training. With `"data": "shared"`, runs land in the repo's `data/`, where
the Library lists them.

## Shared side

`host.py` is the only thing the viewer, the thumbnails, the Explorer and the training launcher use. It
does three things:
- reads every `experiment.json`;
- starts an experiment's process (`worker.py`, which knows nothing about any experiment);
- passes requests to that process.

For a run an experiment owns, the viewer shows only what it declares: its overlay buttons, its layout and
weight buttons, its keys. The viewer's own layout and random-weights buttons are hidden, and its
built-in keys don't apply.

## Adding an experiment


1. Copy the code: `python3 lab/freeze.py lab/experiments/<id> <commit>`. Add `--sub <folder>` when the
   code lived in a subfolder of that commit.
2. Write `replay.py` and `render.py`, starting from a similar experiment's copies.
3. Write `experiment.py` and `experiment.json`.
4. Check it:
   - replaying its best checkpoint gives the saved score;
   - its fresh eval gives the score in its notes;
   - the viewer and the thumbnail draw the same pixels at the same tick.
