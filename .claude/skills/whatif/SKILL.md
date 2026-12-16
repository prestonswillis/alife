---
name: whatif
description: Test a research hypothesis about the wave-switch model end to end — formalize it, design and run the training/eval experiment, compare arms statistically, and write a scientific-method report into the run's notes (data/runs/<run>.md, shown in the web viewer's notes mode). Use when the user types /whatif <hypothesis> or asks "what if we …" and wants it actually tested.
argument-hint: <hypothesis, e.g. "a higher FN weight makes case 11 learn faster">
---

# /whatif — run an experiment from a hypothesis

The user's hypothesis: **$ARGUMENTS**

You run the whole loop yourself: formalize → design → preregister → run → evaluate → analyze → write up.
Work in `/Users/preston/Desktop/Research`. The helper `scripts/whatif.py` does the mechanics:

| command | what it does |
|---|---|
| `python3 scripts/whatif.py knobs` | every training setting an arm can change, with the defaults `main.py --train` uses |
| `python3 scripts/whatif.py area --id S --question Q --short NAME --branch-from RUN [--answer A --answer-run RUN]` | creates (or updates) the experiment's **area** in the viewer's Explorer; it shows as *Planned* until a job is put in it |
| `python3 scripts/whatif.py train --slug S --arm A --area S [--set k=v ...] [--model CKPT] [--run-id hex4]` | trains one arm as a normal job (shows under LIVE in the viewer), blocks until done, prints a JSON summary and records it in `data/whatif/S/arms.json` |
| `python3 scripts/whatif.py eval CKPT [--only heldout,ablations,bradius,grid,robust,threshold,long] [--skip-existing]` | runs eval-suite categories on a checkpoint (fresh seed 777, never the training held-out seed) |
| `python3 scripts/whatif.py compare --control CKPT --treatment CKPT [--metric cases\|case10\|case11\|layouts] [--json out]` | markdown table: both arms, 95% Wilson intervals, Δ points, two-proportion z-test p |

Facts to plan with (measured on this Mac, MPS): training ≈ **4.1 s/step** at grid 64, batch 16 (cost grows ≈ with grid²;
96×96 ≈ 2.3× slower). One held-out eval (1024 episodes) ≈ **1 min**; the full suite ≈ 20 min per checkpoint.
Arms can train in parallel but share the GPU, so two parallel arms each run slower. **The run id is the training
seed** (`int(run_id, 16)`), so two arms never share a seed unless you change code — treat seed as a source of
variance, not a constant.

## 1. Formalize the hypothesis

Read enough to ground it: `config.py`, `whatif.py knobs`, the relevant part of `excitable_ca/` (model, media,
routing), `scripts/eval_*.py` flags, and any existing evals in the viewer table for related runs. Then state:

- **Question** — one sentence.
- **H₁** (directional, falsifiable) and **H₀**.
- **Independent variable** — the one thing that differs between arms, with its control and treatment values.
- **Dependent variables** — one *primary* metric decided now (usually held-out `cases`, or `case11` / `layouts`,
  or steps-to-threshold from the training curve) plus a few secondary ones.
- **Prediction** — what result would support H₁ and what would refute it, with a concrete threshold
  (e.g. "treatment ≥ 3 pts higher on held-out cases, p < 0.05").
- **Controls held fixed** and known **confounds** (seed, checkpoint-selection rule, budget).

If the hypothesis is too vague to test, sharpen it yourself into the closest testable version and say so in the
write-up; only ask the user when two readings would lead to genuinely different experiments.

## 2. Design

Pick the cheapest design that can answer the question:

- **Eval-only** — the manipulation exists at test time (ablation flags, B radius, grid size, noise/damage,
  threshold, long run) → no training; evaluate an existing checkpoint, control = the unmodified eval.
- **Training manipulation** — the variable is a `train_routing_job` argument (`whatif.py knobs`) → one control
  arm with defaults and one treatment arm with `--set`, everything else identical (same `steps`, `grid_size`,
  `layout`, warm-start source or both fresh).
- **Code change** — the variable isn't exposed yet → add it as a new keyword argument / flag whose **default
  reproduces current behaviour exactly**, so existing runs and the user's jobs are unaffected. Tell the user in
  one line what you're adding before you edit model code.

Budget: choose `steps` so the question is answerable (fresh runs usually need ≥ 300 steps to leave chance; warm
starts from a solved checkpoint can use fewer). Use ≥ 2 seeds per arm when the expected effect is small and the
budget allows. **Estimate total wall-clock** (training + evals). If it exceeds ~60 minutes, or needs more than
4 arms, show the plan and estimate and ask before launching; otherwise proceed.

Name the experiment with a short slug (`fn-weight-4`, `no-curriculum`, …).

## 3. Preregister

Before any result exists, write `data/whatif/<slug>/plan.md` with sections 1–2 (question, hypotheses,
variables, prediction, arms table, budget, analysis plan). The final write-up copies it verbatim into Methods,
so the analysis can't drift to fit the data. Note any later deviation explicitly.

### Plan the area

Right after `plan.md`, put the idea on the Explorer as a planned area:

```bash
python3 scripts/whatif.py area --id <slug> --short "<2-4 words>" \
  --question "<the question, plain words, ends with ?>" --branch-from <run the idea grows from>
```

Write the question for a reader, not a log: no run ids, version labels or setting names (e.g. "Does a slower
fade help on new layouts?"). `--branch-from` is the run whose result prompted the idea (the warm-start source
if there is one); it places the area under that run's area. The area shows **Planned** with no score.
If the user only wants the idea queued ("plan", "add to the todo"), stop here and say so.

The viewer updates the area by itself from then on: **Training** while one of its jobs trains, **Evaluating**
while one of its runs is being evaluated, and its best score once nothing is running. Don't edit job files to
change this.

## 4. Run

Launch every arm with Bash `run_in_background: true` (one call per arm), e.g.

```bash
python3 scripts/whatif.py train --slug fn-weight-4 --area fn-weight-4 --arm control   --set steps=400
python3 scripts/whatif.py train --slug fn-weight-4 --area fn-weight-4 --arm treatment --set steps=400 --set fn_weight=4.0
```

Always pass `--area <slug>` so the arms land in the experiment's area. Read each command's first output line to get its run id and tell the user the ids — they can watch them live
under LIVE in the viewer. Then **wait for the completion notifications; don't poll**. If an arm exits non-zero,
read `log_tail` from its summary, fix the cause if it's yours, and rerun that arm.

Never stop, overwrite or delete jobs, checkpoints or eval files you didn't create in this experiment.

## 5. Evaluate

Use the **same checkpoint-selection rule for every arm**: `best_path` from the summary (best on the training
held-out set) unless the plan says final step. Run the categories the hypothesis needs — always `heldout`;
add `ablations` for mechanism claims, `robust` for robustness, `grid` for size generalisation, `threshold`/`long`
for readout or stability claims — in the background, one call per checkpoint. Then:

```bash
python3 scripts/whatif.py compare --control C --treatment T --json data/whatif/<slug>/compare.json
python3 scripts/whatif.py compare --control C --treatment T --metric case11
```

Also pull the learning curves from each arm's job file (`hist` rows: step, cases, heldout_bce, cov, …, q10, q11,
train_loss) — e.g. first step reaching cases ≥ 0.9, best cases, final cases — when the hypothesis is about
learning speed.

## 6. Write up

Write the report to **`data/runs/<treatment-run>.md`** (the viewer's notes mode shows this file for the run),
and a short `data/runs/<control-run>.md` that points to it. Keep a copy at `data/whatif/<slug>/report.md`.
Follow the scientific method, in this order:

```markdown
# What if <hypothesis in plain words>?

**Verdict:** <supported / not supported / inconclusive> — <one sentence with the primary number>.

## 1. Hypothesis
Question · H₁ · H₀ · independent / dependent variables · prediction (from plan.md, unchanged)

## 2. Methods
Arms table (arm, run id, the setting that differs, steps, warm start, seed=run id) · training protocol
(the rest of the settings, from the summary's `settings`) · checkpoint selection · evaluation protocol
(suite categories, episodes, fresh seed 777) · statistics (Wilson 95% intervals, two-proportion z-test,
α = 0.05) · deviations from plan.md, if any

## 3. Results
Primary metric first, then secondary tables (paste `compare` output) and learning-curve numbers.
Report numbers, not adjectives.

## 4. Discussion
Does the evidence support H₁ against H₀, and how strongly (effect size and interval, not just p)?
Mechanism: what in the model explains it. Alternative explanations. Limitations — seeds per arm
(training-seed variance is usually larger than eval sampling error), budget, multiple comparisons
(the z-tests are uncorrected), checkpoint selection.

## 5. Conclusion and next experiment
One paragraph, then the single most informative follow-up.
```

Be honest about weak evidence: a single seed per arm can show a difference but cannot establish one; say
"consistent with" rather than "shows" when that's the case.

Then close the area with its finding, in one plain sentence, and the run whose score it should show:

```bash
python3 scripts/whatif.py area --id <slug> --answer "<one-sentence finding>" --answer-run <treatment-run>
```

## 7. Report back

Tell the user in a few sentences: the verdict with the primary number, the run ids, and where the notes are
(open run `<treatment-run>` in the viewer and press the notes button, or `data/runs/<run>.md`).
