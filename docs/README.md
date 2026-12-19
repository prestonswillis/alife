# docs — documents by experiment

Each folder is one line of research; its code lives in `lab/experiments/`.

| folder | what | lab experiments |
|---|---|---|
| `wave_switch/paper/brief/` | the research brief (LaTeX, figures, `make_*.py` that rebuild them from `data/`) | `wave_switch`, `lean_switch`, the switch ablations |
| `wave_switch/paper/self-organized-switch/` | the self-organized-switch paper (LaTeX, robustness figures, `update_from_174a.py`) | same |
| `organism/` | organism / TNCA era: `literature/` (write-ups, review, methodology, paper plan), `specs/` (old `main.py` specs), `sources/` (PDFs), `media/` | `organism_*` |
| `fractal_growth/research/` | literature review on learned growth rules for fractals: `reports/` (the report), `notes/` (its research notes) | none yet |

New research reports go in `docs/<topic>/research/{notes,reports}/`. Run write-ups stay in `data/runs/<run>.md`.
