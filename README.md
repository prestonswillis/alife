# Seeds — learned cellular automata on simulated media

Research on neural cellular automata that learn to compute, mainly the **wave switch**: a learned CA configures a
resistive, excitable medium so that waves from inputs A and B produce P = A AND NOT B and S = A AND B at outputs
placed anywhere on the grid. Plus ablations (no medium, NCPU-style CA, reaction-diffusion), and the earlier
organism / CPPN experiments. **Seeds** is the viewer for all of it: runs, the Explorer tree of experiments,
live sims, evals and run notes.

## Layout

| path | what |
|---|---|
| `lab/experiments/<id>/` | one folder per experiment: its code (`code/` frozen, or `versions/<v>/`), replay, panels, evals; see `lab/README.md`. All experiment-specific logic lives here |
| `lab/experiments/wave_switch/src/` | the switch's working code: `main.py` (trainer), `config.py`, `excitable_ca/` (model, media, `routing.py`), its evals (`scripts/eval_*.py`) and tests (`tests/`). New runs train with it; each launch freezes it into `versions/` |
| `web_viewer/` | the Seeds viewer server (FastAPI, port 8765) and its static UI; generic, knows no experiment |
| `scripts/` | `whatif.py` (run an experiment end to end, generic), `stage.py` (stage, test and promote server-code changes), `run_notes/` |
| `data/` | checkpoints, job files (`jobs/`), run notes (`runs/<run>.md`), experiment plans (`whatif/`), Explorer areas (`areas/`), logs |
| `desktop/Seeds/` | the Mac app wrapper; `desktop/Seeds/build.sh` builds `dist/Seeds.app` |
| `docs/<experiment>/` | documents by experiment: `docs/wave_switch/paper/` (LaTeX: the research brief and the self-organized-switch paper), `docs/organism/` (organism-era literature, specs, source PDFs, media), `docs/fractal_growth/research/` (literature report for the fractal-growth idea); see `docs/README.md` |
| `archive/` | organism-era code kept for reference (old experiments, pureples, CPPN tools); nothing imports it |

## Common commands

```bash
python3 web_viewer/server.py                       # the viewer at http://127.0.0.1:8765
python3 scripts/whatif.py knobs                    # every training setting and its default
python3 scripts/whatif.py train --slug S --arm A --area S --set steps=300
python3 scripts/whatif.py eval data/route_<run>_gen<N>_*.pt --only heldout
python3 scripts/stage.py new NAME                  # change viewer / lab / model code safely:
python3 scripts/stage.py test NAME                 #   edit staging/NAME/, test it on port 8766,
python3 scripts/stage.py promote NAME --yes        #   then promote (backed up, rechecked, auto-rollback)
cd lab/experiments/wave_switch/src && python3 -m pytest tests   # the switch's tests
python3 lab/experiments/wave_switch/src/main.py               # interactive switch viewer (run from the repo root)
```

Training a switch run writes `data/route_<run>_gen<N>_<score>_cov<c>.pt` checkpoints and a job file in
`data/jobs/`; the run id (4 hex digits) is also its training seed. Each run's write-up is `data/runs/<run>.md`,
shown in the viewer's notes mode.

## Requirements

Python 3.12, PyTorch (MPS or CUDA), FastAPI + uvicorn for the viewer, PyOpenGL for the switch `main.py`'s interactive mode.
