# Seeds — learned cellular automata on simulated media

Research on neural cellular automata: one small learned rule, run by every cell at once, trained to compute, to build
shapes and to keep working on layouts and starts it has never seen. **Seeds** is the research environment the work
runs in. Every experiment is a question, every run an answer to it, and every answer gets a write-up and an evaluation.

## Seeds

**Every experiment as a question.** The Explorer lays out the whole research: each experiment's question, the answer
its runs gave, their scores, and which run continued or branched from which. Each run's thumbnail plays live.

<img src="docs/readme/seeds_explorer.jpg" width="820" alt="The Explorer: experiments as question cards with their answers, score badges and live run thumbnails, linked by which run continued from which">

**Any run, played back beside its write-up.** Pick a run and a checkpoint, and it plays live with its experiment's
own code, next to the run's notes: hypothesis, methods, results and a one-line verdict.

<img src="docs/readme/seeds_run.jpg" width="820" alt="A run open in Seeds: the run list, the sim of a triangle sheet rolled into a tube, its error curve, and the run's notes">

**Every result in one table.** A checkpoint's evaluations sit together: fresh held-out layouts, ablations, other grid
sizes, noise and damage.

<img src="docs/readme/seeds_evals.jpg" width="820" alt="A run's Evaluations tab: held-out, ablation, B spread radius, grid size and noise results for one checkpoint, beside the live sim">

Seeds is a web viewer (`web_viewer/`, FastAPI) with a Mac app around it (`desktop/`). Experiments live in
`lab/experiments/<id>/`, run write-ups in `data/runs/<run>.md`, and documents in `docs/<experiment>/`.

## Highlights

Each clip is the run's best checkpoint, played through the viewer's own render path (`lab.host.open_sim`).

### A growing triangle sheet folds itself into a tube — `cd34`

<img src="docs/readme/sheet_fold_cd34.gif" width="320" alt="A small triangle sheet grows and rolls itself into an open tube">

A few cells grow into a triangle sheet and roll it into a cylinder. Each cell senses
which way its neighbours' signals rise. It folded **98.0%** of 256 held-out starts (251/256), against 89.8% for
the same model without that sense (z = 3.89, p = 0.0001). It does not yet hold the shape on a run twice as long.
[Notes](data/runs/cd34.md) · `lab/experiments/sheet_fold/`

### A closed prism grows into a capped cylinder — `5c30`

<img src="docs/readme/mesh_grow_5c30.gif" width="320" alt="A small closed prism grows by splitting edges into a capped cylinder">

A closed prism of 8 triangles grows to 512 by splitting its stretched edges, and shapes itself to a capped
cylinder. It never sees its position or the target. Held-out mean fit is 0.115 radii over 256 starts. That is
close, but none of the starts reached the 0.1 "shaped" mark. [Notes](data/runs/5c30.md) · `lab/experiments/mesh_grow/`

### A learned switch on a resistive medium, 96×96 — `174a`

<img src="docs/readme/wave_switch_174a.gif" width="320" alt="Waves from inputs A and B spread across a 96 by 96 medium; the right output lights up in each case">

Two CAs set the conductance of a resistive medium so that waves from inputs A and B give P = A AND NOT B and
S = A AND B, with all four ports placed at random. The clip plays A alone (P fires), then A and B (S fires).
On 1,024 fresh held-out episodes at 96×96, **95.9%** were fully correct (95% CI 94.5–97.0).
[Notes](data/runs/174a.md) · `lab/experiments/wave_switch/`

### The same switch on a bistable medium — `f7ff`

<img src="docs/readme/bistable_f7ff.gif" width="320" alt="Sharp-edged waves on a bistable medium route A and B to the right output">

The same task after the medium is ramped from the ordinary resistive response to a bistable one, where cells
snap on or off. On 1,024 fresh held-out episodes, **99.6%** were fully correct (95% CI 99.0–99.8). It lights about 92% of the grid,
though, so it is closer to flooding the medium than to a compact switch.
[Notes](data/runs/f7ff.md) · `lab/experiments/bistable_medium/`

## Earlier work: evolved organisms

Before the NCAs, the research evolved CNN-controlled organisms that harvest and share energy on a noise terrain.
Two screenshots of that simulation:

<img src="docs/organism/media/Screenshot%202026-05-30%20at%205.47.02%E2%80%AFPM.png" width="420" alt="Organism simulation: many ring-shaped organisms spread across the terrain">
<img src="docs/organism/media/Screenshot%202026-06-02%20at%202.56.24%E2%80%AFAM.png" width="420" alt="Organism simulation: a single organism coloured by energy sharing">

## Layout

| path | what |
|---|---|
| `web_viewer/` | the Seeds viewer server (FastAPI, port 8765) and its static UI; generic, knows no experiment |
| `desktop/Seeds/` | the Mac app wrapper; `desktop/Seeds/build.sh` builds `dist/Seeds.app` |
| `lab/experiments/<id>/` | one folder per experiment: its code (`code/` frozen, or `versions/<v>/`), replay, renderer, panels, evals; see `lab/README.md` |
| `lab/experiments/wave_switch/src/` | the switch's working code: trainer (`main.py`), `config.py`, `excitable_ca/`, evals and tests |
| `scripts/` | `whatif.py` (run an experiment end to end), `stage.py` (stage, test and promote server-code changes), `run_notes/` |
| `data/` | checkpoints, job files (`jobs/`), run notes (`runs/<run>.md`), experiment plans (`whatif/`), Explorer areas (`areas/`), logs |
| `docs/<experiment>/` | documents by experiment, e.g. `docs/wave_switch/paper/` (LaTeX brief and paper); see `docs/README.md`. `docs/readme/` holds this page's clips |
| `archive/` | organism-era code kept for reference; nothing imports it |

## Running

```bash
python3 web_viewer/server.py                       # the viewer at http://127.0.0.1:8765
desktop/Seeds/build.sh                             # or build the Mac app into dist/Seeds.app
```

Other common commands:

```bash
python3 scripts/stage.py new NAME                  # change viewer / lab / model code safely:
python3 scripts/stage.py test NAME                 #   edit staging/NAME/, test it on port 8766,
python3 scripts/stage.py promote NAME --yes        #   then promote (backed up, rechecked, auto-rollback)
cd lab/experiments/wave_switch/src && python3 -m pytest tests   # the switch's tests
```

Training writes checkpoints named `<prefix>_<run>_gen<N>_<score>….pt` to `data/` and a job file to `data/jobs/`.
The run id (4 hex digits) is also its training seed. Each run's write-up is `data/runs/<run>.md`, shown in the
viewer's notes mode.

## Running experiments with `/whatif`

Experiments here are run from a hypothesis, with the `/whatif` skill for Claude Code
(`.claude/skills/whatif/SKILL.md`). Open Claude Code in this folder and type the idea:

```
/whatif a higher false-negative weight makes case 11 learn faster
```

Claude then runs the whole loop and reports back with the verdict, its main number and the run ids:

1. **Formalize.** Turns the idea into a question, H₁ and H₀, one independent variable, a primary metric and a
   prediction with a threshold.
2. **Design.** Picks the cheapest test that can answer it:
   - an eval of an existing checkpoint;
   - a control and a treatment arm that differ in one setting;
   - a new setting whose default keeps current behaviour.

   It asks first if the plan would take over about an hour or need more than four arms.
3. **Preregister.** Writes `data/whatif/<slug>/plan.md` before any result exists, and adds the question to the
   Explorer as a planned area.
4. **Run.** Trains each arm as a normal job, shown under LIVE in Seeds, with notes started in `data/runs/<run>.md`.
   An arm that stops learning is stopped and reported as a result, not rerun.
5. **Evaluate.** Runs the same evals on every finished arm, picking checkpoints by the same rule, on fresh held-out
   layouts (seed 777) never used in training. Arms are compared with 95% Wilson intervals and two-proportion z-tests.
6. **Write up.** Writes the report into the run's notes: hypothesis, methods copied from the plan, results,
   discussion with limitations, and the next experiment. Then it closes the Explorer area with its finding.

To start from something other than the experiment taking new runs, name it in the hypothesis (for example "in the
sheet experiment, what if …"). The same steps can be run by hand with `scripts/whatif.py`:

```bash
python3 scripts/whatif.py knobs                    # the settings an arm can change, with defaults
python3 scripts/whatif.py area --id S --short NAME --question "Q?" --branch-from RUN
python3 scripts/whatif.py train --slug S --area S --arm control   --set steps=400
python3 scripts/whatif.py train --slug S --area S --arm treatment --set steps=400 --set fn_weight=4
python3 scripts/whatif.py eval data/route_<run>_gen<N>_*.pt --only heldout,ablations
python3 scripts/whatif.py compare --control CKPT_A --treatment CKPT_B
```

`train` blocks until the arm finishes and records it in `data/whatif/<slug>/arms.json`. Pass `--experiment <id>`
to train with another experiment's code.

## Requirements

Python 3.12, PyTorch (MPS or CUDA), FastAPI + uvicorn for the viewer, Pillow for rendering, PyOpenGL for the
switch's interactive `main.py`.
