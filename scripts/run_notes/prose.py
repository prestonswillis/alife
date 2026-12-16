V3_METHODS = (
    "Two neural cellular automata set the per-cell conductance *g* and damping θ of a fixed resistive medium on a "
    "torus, u′ = inflow / (inflow + 1 + leak·θ). A configuration CA runs for 128 ticks while beacons mark the ports; "
    "a run CA then corrects A's field every tick for the 96 routing ticks. Task: case 10 (A on, B off) → P active, "
    "S quiet; case 11 (A and B on) → S active, P quiet. A, B, P and S are placed at random in each layout (or on one "
    "fixed layout during a curriculum's first stage). Trained with exact gradients and class-balanced BCE.")
V3_TEST = (
    "**Test sets.** During training, 128 held-out episodes (64 random layouts × cases 10 and 11, seed `HELDOUT_SEED`) "
    "were scored every 10 steps and used to pick checkpoints. The fresh test (`scripts/eval_fresh.py`) uses 1024 "
    "episodes drawn with seed 777, never used for training or selection.")

ERAS = {
    'cargo': dict(
        name='CNN-ES cargo routing (pre-V1)', metric='fitness', milestones=False, evaluable=False,
        methods=("A small CNN routes a cargo token across a lattice from a central source to destination pads, "
                 "trained by evolution strategies (population of genomes; the CNN's kernels come from the genome). "
                 "Per the cargo config of that time, a pad scores 50 × deliveries − 0.1 × trajectory RMSD, so a score "
                 "just under 50 means the cargo was delivered and the remainder is the RMSD penalty."),
        test="**Test set.** None separate: the score is the best genome's training fitness."),
    'field': dict(
        name='Continuous field adder (pre-V1)', metric='full score', milestones=True, evaluable=False,
        methods=("A 2-channel residual neural CA (field ← tanh(field + Δ)) on a symmetric anode / cathode / anode map "
                 "is trained to drive the output to (a − b)/2 for input potentials a and b. The loss combines a PID "
                 "trajectory term, a finite-difference sensitivity term and gradient balancing, with a persistent "
                 "state pool and a curriculum on the gap between inputs."),
        test=("**Test set.** 32 fixed random (a, b) pairs, seed 20241202. A silent field already scores 0.772 on "
              "this set, so only scores well above that mean the field computes something; the logged sensitivities "
              "dC/dA and dC/dB should approach +0.5 and −0.5.")),
    'mux': dict(
        name='Excitable packet multiplexer (pre-V1)', metric='accuracy', milestones=True, evaluable=False,
        methods=("A learned CA steers packets on a fixed excitable medium (5-tick refractory period) to one of two "
                 "outputs chosen by a control input — the gradient-steered causal packet multiplexer."),
        test=("**Test set.** 32 balanced pairs (seed 20241202). A silent grid scores 0.500 accuracy and 0 route "
              "accuracy.")),
    'xor': dict(
        name='V1 — learned CA with excitable-media interfaces', metric='accuracy', milestones=True, evaluable=False,
        methods=("A learned CA on an excitable medium computes XOR of inputs A and B at output P, scored from "
                 "full-grid logits, with A, B and P placed at random in every episode."),
        test=("**Test set.** 32 balanced episodes (seed 20261203). Reference points: silent = 0.500, OR = 0.750, "
              "XOR = 1.000.")),
    'router': dict(
        name='Waveguide router', metric='accuracy', milestones=False, evaluable=False,
        methods=("On a 64×64 grid a CA lays down a waveguide during a warm-up so that a wave from A or B reaches P "
                 "(OR routing). A coverage term pushes the lit fraction of the grid down, applied only while arrivals "
                 "stay ≥ 0.95 when P should fire and ≤ 0.05 when it should not (a Lagrange-style λ)."),
        test="**Test set.** 32 balanced episodes covering all four input cases."),
    'v2': dict(
        name='V2 — wave transistor / switch, fixed layout', metric='accuracy', milestones=True, evaluable=False,
        methods=("Fixed layout on a 64×64 excitable medium. *Transistor:* P reads A's channel and should fire for A "
                 "and not B. *Switch* (sink architectures): P = A and not B, S = A and B. In the config + run CA "
                 "variants a configuration CA lays down wires from P/A/B/S beacons during a 128-tick warm-up and a "
                 "run CA reshapes A's channel live from B's control wave."),
        test="**Test set.** The four input cases on the one fixed layout, so 'held-out' here means the same layout."),
    'mod': dict(
        name='Wave transistor — config + modulator', metric='accuracy', milestones=True, evaluable=False,
        methods=("A configuration CA plus an 8-dimensional modulator network (residual 0.1) act on a straight wire "
                 "from A to P with B's gate beside it; drift and silence penalties, and rollback to the last good "
                 "checkpoint after regressions (up to 10)."),
        test="**Test set.** 32 balanced episodes over the four input cases."),
    'v3': dict(name='V3 — learned CA switch on a resistive medium', metric='cases', milestones=True, evaluable=True,
               methods=V3_METHODS, test=V3_TEST),
    'v17': dict(name='V3 variant — shared B channel (v17 / v18)', metric='cases', milestones=True, evaluable=False,
                methods=V3_METHODS + (" This family (`…_shared_v17`) shares B's channel weights and turns off CA decay "
                                      "and run-time θ; `…_scalar_v18` also makes conductance a scalar with fixed θ."),
                test=V3_TEST + (" **The current code cannot load v17 / v18 checkpoints** (`routing_model_from_blob` accepts only "
                                 "v14, v15_lean and v16), so this family has no fresh-seed test; only the training held-out numbers below exist.")),
    'lean': dict(name='V3 lean — no run-time θ, no CA decay (v15)', metric='cases', milestones=True, evaluable=True,
                 methods=V3_METHODS + " The lean architecture drops the run-time θ correction and CA decay, which ablations had shown unused.",
                 test=V3_TEST),
    'leaky': dict(name='V3 leaky CA (v16)', metric='cases', milestones=True, evaluable=True,
                  methods=V3_METHODS + " v16 restores CA decay (a leaky CA state) but keeps run-time θ off.",
                  test=V3_TEST),
}

PROSE = {}

# ------------------------------------------------------------------ cargo (CNN-ES)
for r, extra in {
    '872c': "the first of two identical-looking 100-generation runs on the default map",
    '1f17': "a repeat of `872c`'s setup on the default map",
}.items():
    PROSE[r] = dict(
        era='cargo', title='CNN-ES cargo delivery on the default map',
        verdict=("Delivered the cargo on every pad from generation 1; evolution only shaved the RMSD penalty, from "
                 "49.645 to ~49.685 around generation 70."),
        question=(f"This run is {extra}. Can evolution strategies find a CNN that reliably delivers cargo from the "
                  "source to the pads, and then improve how directly it travels?"),
        results=("The best fitness sat at 49.645 for ~70 generations, stepped to ~49.68, and stayed there. Final "
                 "deliveries = 1.0 and trajectory RMSD ≈ 3.15."),
        discussion=("Delivery was solved immediately, so the score was saturated: what remained was a 0.1 × RMSD "
                    "term worth at most a few tenths of a point. ES had almost no gradient to follow, which is why "
                    "the curve is two flat steps. `872c` and `1f17` ended within 0.0005 of each other, consistent "
                    "with the same optimum found twice."),
        limits=['The fitness function was later replaced, so these scores are not comparable with any later run.'],
        conclusion=("The default map was too easy for this fitness: it separates 'delivers' from 'doesn't', but "
                    "barely ranks routes once delivery works."),
        next="Harder maps (`f7e3`, `7cfd`) or a fitness that rewards speed, which the later episode mode added.")
PROSE['f7e3'] = dict(
    era='cargo', title='CNN-ES cargo delivery on the far map',
    verdict="Started below zero (no delivery) and found delivery at generation ~22–37, ending at 49.25 when stopped at generation 48.",
    question="With the destination moved far from the source ('far' map), can ES still find a delivering CNN, and how many generations does it need?",
    results="Fitness went −0.81 → −0.62 (no delivery) → 24.3 (one pad) → 49.25 (both pads) by generation 37; RMSD at the end was 7.5.",
    discussion=("Unlike the default map, the far map starts with no delivery, so the curve shows real search: two "
                "jumps of ~25 points as each pad was reached. The higher RMSD (7.5 vs ~3.2) reflects the longer path."),
    limits=['The fitness function was later replaced, so these scores are not comparable with any later run.'],
    conclusion="Distance makes the task non-trivial for ES, and the far map was solved within ~40 generations.",
    next="The four-destination map (`7cfd`).")
PROSE['7cfd'] = dict(
    era='cargo', title='CNN-ES cargo delivery on the four-destination map',
    verdict="Delivered from generation 1 on part of the map (36.7) and reached 49.26 by generation ~33; stopped at 58 of 100.",
    question="With four destinations at 90° ('far4' map), does the same ES setup find a CNN that serves every destination?",
    results="Fitness held at 36.67 for ~25 generations, crept to 36.76, then jumped to 49.26 at generation ~33; final RMSD 7.4.",
    discussion=("The plateau at ~36.7 followed by a jump to ~49.3 suggests a qualitative change in routing rather "
                "than gradual tuning, as on the far map. The final score is close to the far map's, so the "
                "four-destination layout was not much harder once found."),
    limits=['The fitness function was later replaced, so these scores are not comparable with any later run.'],
    conclusion="ES solved the four-destination map, but the score cannot tell how evenly the destinations are served.",
    next="Report the per-destination scores rather than the aggregate.")

# ------------------------------------------------------------------ field adder
field_runs = {
    '27b0': ('first curriculum run (200 steps, older test set)',
             "Reached 0.925 by step 200 after a dip around step 80 when the gap curriculum widened.",
             "The full score fell from 0.58 to 0.17 near step 80, then recovered to 0.92 by the end as the gap reached 4. "
             "This run used an older test set where silence scores 0.588 rather than 0.772.",
             "The dip is the curriculum's doing: when the input gap widened the old solution stopped fitting and the "
             "field had to relearn. It recovered, but to a lower score than the later random-field runs.",
             "The curriculum works but costs a temporary collapse; starting at the full gap (later runs) avoids it."),
    '6b38': ('random-field run (stopped at 165 / 200)',
             "Reached 0.968 by step 165, with sensitivities close to target (dC/dA = +0.53, dC/dB = −0.44).",
             None, None, None),
    '859d': ('random-field run', "Reached 0.975 (final 0.957); sensitivities +0.42 / −0.49 against targets +0.5 / −0.5.", None, None, None),
    'd573': ('random-field run — best of the sweep', "Best of the field-adder runs: 0.983, with the lowest final MSE (0.0010).", None, None, None),
    '216f': ('random-field run', "Reached 0.980; final sensitivities +0.47 / −0.50, the closest to target in the sweep.", None, None, None),
    '237e': ('random-field run — slowest of the sweep', "Reached 0.956, the lowest of the random-field runs, and needed 119 steps to pass 0.9.", None, None, None),
    'a79a': ('random-field run (stopped at 156 / 200)', "Reached 0.976 by step 156, when it was stopped.", None, None, None),
}
for r, (desc, verdict, results, disc, concl) in field_runs.items():
    PROSE[r] = dict(
        era='field', title=f"field adder (a − b)/2 — {desc}",
        verdict=verdict,
        question=("Can a residual neural CA hold a continuous field whose output tracks (a − b)/2 for unseen input "
                  "pairs, rather than settling into a silent field that already scores 0.772?"),
        results=results or ("Six runs from random initial fields (`6b38`, `859d`, `d573`, `216f`, `237e`, `a79a`) "
                            "used the same setup; this one is compared with them in the discussion."),
        discussion=disc or ("All six random-field runs cleared the silent baseline (0.772) and ended between 0.956 and "
                            "0.983, with sensitivities near ±0.5, so the field genuinely responds to both inputs in "
                            "the right directions. The spread between runs (≈ 0.03) is the seed-to-seed variation of "
                            "this setup."),
        limits=['The held-out set is 32 pairs, so differences of a few hundredths between runs are within noise.'],
        conclusion=concl or "The field adder is reliably learnable; this run is one sample of that.",
        next="This line ended when the project moved to excitable media; no follow-up is pending.")

# ------------------------------------------------------------------ mux
PROSE['dc00'] = dict(
    era='mux', title='packet multiplexer — fresh run that stalled at 0.75',
    verdict="Plateaued at 0.75 accuracy (route accuracy 0.5) after 200 steps, but its final weights were the starting point for `0f45`, which solved the task.",
    question="Can a CA learn from scratch to steer packets to the output selected by the control input?",
    results="Accuracy rose from 0.50 to a peak of 0.84 around steps 80–100, then settled at 0.72–0.78; route accuracy ended at 0.5.",
    discussion=("Route accuracy 0.5 means packets reached the right output for only one of the two control "
                "settings: the CA learned a fixed path but not the switching. It is kept because `0f45` continued from "
                "its final checkpoint and reached 1.0 within 23 steps, so dc00 did most of the work."),
    limits=[],
    conclusion="A fresh run learns the path but not the switch in 200 steps.",
    next="See `0f45` for the continuation.")
PROSE['0f45'] = dict(
    era='mux', title='packet multiplexer — continuation of dc00, solved',
    verdict="Continuing from `dc00`'s final weights, it reached 1.0 accuracy and 1.0 route accuracy by step 23.",
    question="Does more training from `dc00`'s path-only solution add the control-dependent switching?",
    results="Started at 0.75 / route 0.5 and passed 0.9 at step 13 and 1.0 at step 23; over the rest of the run it moved between 0.78 and 1.0.",
    discussion=("The switch was learned quickly once a path existed, suggesting the hard part is getting packets to "
                "an output at all. The later swings (down to 0.78) and a coverage of 0.25 — ten times the fresh runs' — "
                "say this solution lights much of the grid and is less stable than `3cb2` / `378d`."),
    limits=['32 held-out pairs; the swings after step 23 mean the step a checkpoint is taken from matters.'],
    conclusion="Warm-starting from a path-only solution solves the multiplexer fast, at the cost of a high-coverage, less stable solution.",
    next="None pending; this line was superseded by V1.")
for r, step in (('3cb2', 39), ('378d', 38)):
    other = '378d' if r == '3cb2' else '3cb2'
    PROSE[r] = dict(
        era='mux', title='packet multiplexer — fresh run, solved',
        verdict=f"Solved from scratch: 1.0 accuracy and 1.0 route accuracy from step {step}, held for the rest of the 200 steps.",
        question="Can a CA learn from scratch to steer packets to the output selected by the control input?",
        results=f"BCE fell to 0.025 and coverage stayed near 0.024 (about 2% of the grid lit); `{other}`, the same setup, solved at a similar step.",
        discussion=(f"Two fresh runs (`3cb2`, `378d`) both solved by step ~40 with low coverage, while `dc00` stalled "
                    "at 0.75, so this setup succeeds most of the time but not always. The low coverage means the packets "
                    "travel along narrow paths rather than flooding the grid."),
        limits=['32 held-out pairs on a fixed map: no test of other placements.'],
        conclusion="The multiplexer is learnable from scratch, cleanly, in under 50 steps.",
        next="None pending; this line led to V1 (random placements, XOR).")

# ------------------------------------------------------------------ V1 XOR
PROSE['8706'] = dict(
    era='xor', title='V1 — XOR on an excitable medium with random placements',
    verdict="Reached 1.0 on XOR (all four cases) by step 90 and held it through step 1610, when it was stopped (of 6250 planned).",
    question="Can a learned CA compute XOR — which no single threshold can — through an excitable medium, with A, B and P at new positions in every episode?",
    results="Started at 0.500 (silent); the OR level (0.75) was passed at step 50 and XOR (1.0) at step 90. Latency settled at 9 ticks.",
    discussion=("XOR is the hard case because it requires A and B together to cancel; reaching 1.0 means the CA "
                "learned that cancellation, not just routing. This was released as V1.0 (100% XOR, full-grid scoring). "
                "Scoring from full-grid logits is generous — the output is read wherever the model wants — which the "
                "later port-based tasks removed."),
    limits=['32 held-out episodes; no fresh-seed or ablation tests exist for this generation.',
            'Full-grid scoring makes the result easier than the later port-based tasks.'],
    conclusion="Excitable media plus a learned CA can compute XOR with random placements.",
    next="This led to V2 (wave transistor with fixed ports).")

# ------------------------------------------------------------------ routers
PROSE['5572'] = dict(
    era='router', title='waveguide OR router — trivial full-coverage solution',
    verdict="Scored 1.0 from step 1, but with coverage 1.000: the whole grid lights up, so P always sees the wave. The coverage hinge (> 0.3) never pulled it down.",
    question="With a coverage hinge at 0.3 and a spread weight of 0.05, does the router learn a narrow waveguide from A or B to P?",
    results="Accuracy and coverage both stayed at 1.000 for all 950 steps; latency ~29 ticks.",
    discussion=("Flooding the grid satisfies OR trivially, and the coverage penalty was too weak to leave that "
                "optimum. The later routers (`4873`, `0954`) fixed this with a λ that only pushes coverage down while "
                "the arrival margins hold."),
    limits=['A full-coverage solution says nothing about routing.'],
    conclusion="A weak coverage term leaves the flood solution in place.",
    next="Constrained coverage (`4873`, `0954`).")
PROSE['4873'] = dict(
    era='router', title='waveguide OR router — constrained coverage to 0.30',
    verdict="Kept 1.0 accuracy while coverage fell from 1.00 to 0.30, with firing peaks ≥ 0.97 and silent peaks at 0.",
    question="Does a coverage λ that only acts while arrivals stay ≥ 0.95 / ≤ 0.05 shrink the lit area without breaking OR routing?",
    results="Accuracy stayed at 1.0 throughout; coverage fell to 0.42 at step 240 and 0.295 at step 250, when the run was stopped.",
    discussion=("The constrained λ did what `5572`'s hinge could not: it traded area for nothing in accuracy. Coverage "
                "was still falling when the run stopped, so 0.30 is not where it would have settled."),
    limits=['Fixed layout (A, B left; P right).'],
    conclusion="Constrained coverage turns a flood into a waveguide.",
    next="Run longer (see `0954`).")
PROSE['0954'] = dict(
    era='router', title='waveguide OR router — coverage down to 0.14',
    verdict="Narrowed the waveguide to 14% coverage (best checkpoint, gen 950) with 1.0 accuracy and firing peaks ≥ 0.99.",
    question="Run longer than `4873`, with a drive margin of 0.1: how narrow can the waveguide get?",
    results="Accuracy dipped to 0.75 around steps 160–240 while λ pushed coverage down, then returned to 1.0; coverage reached 0.14 at gen 950 and 0.11 at 980.",
    discussion=("Coverage went 0.30 (`4873`) → 0.14 here. The dip to 0.75 is the cost of λ pushing too hard before "
                "the margins recovered."),
    limits=['Fixed layout (A, B left; P right).'],
    conclusion="The router reaches ~11–14% coverage, close to the 0.15 target.",
    next="This line became the transistor (V2).")

# ------------------------------------------------------------------ V2
PROSE['fa9f'] = dict(
    era='v2', title='wave transistor — single CA, solved',
    verdict="Solved the fixed-layout transistor (P = A and not B) at step 90, with firing peaks ≥ 0.95 and silent peaks ≤ 0.05, but coverage stayed at ~1.0.",
    question="Can a single CA, trained with surrogate gradients, make P fire for A alone and stay silent when B is also on?",
    results="Accuracy sat at 0.75 (case 11 wrong: P fired despite B) until step 90, then 1.0 to the end.",
    discussion=("The single CA solves the logic, but coverage ~1.0 means the whole grid is active: B blocks A by "
                "flooding rather than through a structured gate."),
    limits=['Fixed layout; surrogate gradients.'],
    conclusion="The transistor is learnable with one CA, but not with a compact structure.",
    next="Separate configuration and run CAs (`4072`).")
PROSE['4072'] = dict(
    era='v2', title='wave transistor — configuration + run CA, solved',
    verdict="Solved at step 80 with coverage 0.50 — half of the single CA's — though margins were thinner (weakest firing 0.80, strongest silent 0.20).",
    question="Does splitting the model into a configuration CA (wires from beacons) and a run CA (live control) solve the transistor with less of the grid?",
    results="0.75 until step 80, then 1.0; coverage fell to 0.50–0.57.",
    discussion=("The two-CA split halved coverage versus `fa9f` and solved slightly sooner. Thinner margins mean "
                "the outputs sit closer to threshold."),
    limits=['Fixed layout; surrogate gradients.'],
    conclusion="The configuration + run CA split is the better design; every later model uses it.",
    next="Add a sink output S (`05ad`).")
PROSE['05ad'] = dict(
    era='v2', title='wave switch with a sink — collapsed to silence',
    verdict="Failed: a brief 0.75 at step 60, then the grid went silent (coverage 0.003) and stayed at 0.5. Kept because its gen-60 checkpoint started the line that solved the switch (`4dbf` → `3003` → `d75c`).",
    question="Add a second output S: P = A and not B, S = A and B. Can the configuration + run CA learn the full switch?",
    results="By step 100 the activity had died out (coverage 0.003, latency 0); loss rose to 2.0.",
    discussion=("Collapse to silence is the cheap optimum for the coverage term once arrivals fail. The gen-60 "
                "checkpoint, taken before the collapse, was still useful."),
    limits=['Surrogate gradients.'],
    conclusion="The sink task collapsed under the coverage pressure from scratch.",
    next="Continue from gen 60 with exact gradients (`4dbf`).")
PROSE['4dbf'] = dict(
    era='v2', title='wave switch — exact gradients from 05ad, stuck at 0.75',
    verdict="Did not solve the switch: 0.75 for most of the 300 steps (case 10 wrong — P never fired for A alone).",
    question="Do exact gradients, continuing from `05ad` gen 60, get past the case-10 failure?",
    results="Held 0.75 (balanced accuracy 0.917) from step ~140 to the end; coverage 0.69, latency ~81.",
    discussion="Exact gradients stopped the collapse but did not fix case 10; the model kept one case wrong.",
    limits=[],
    conclusion="Stable but stuck: the problem is the optimisation, not the gradient estimator.",
    next="Lower learning rate (`3003`).")
PROSE['3003'] = dict(
    era='v2', title='wave switch — lower learning rate, still 0.75',
    verdict="Held 0.75 for 250 steps at lr 1e-4 with a fresh optimizer; case 10 still wrong. Its final checkpoint is what `d75c` continued from.",
    question="Does a lower learning rate (1e-4, 50-step warm-up) let the switch escape the case-10 failure?",
    results="0.75 throughout; peak margins improved slightly (silent peak 0.84 → 0.53).",
    discussion="The margin improvement shows the model was still learning, just not on case 10.",
    limits=[],
    conclusion="Lower learning rate alone was not enough.",
    next="Train each case once per step with a restored optimizer (`d75c`).")
PROSE['d75c'] = dict(
    era='v2', title='V2 — wave switch solved on the fixed layout',
    verdict="Solved the switch: all four cases right from step 240, with firing peaks ≥ 0.86 and silent peaks ≤ 0.15. Its gen-500 checkpoint is the V2.0 release.",
    question="Training on each case exactly once per step (batch 4) with the optimizer restored from `3003`: does case 10 finally come right?",
    results="Accuracy dipped to 0.5 around step 60, reached 1.0 at step 240 and stayed there to step 750.",
    discussion=("Balancing cases within each batch was the missing piece: earlier runs saw the cases in random "
                "proportions, and case 10 lost out. This is the 100% fixed-layout result."),
    limits=['Fixed layout only: one geometry, so nothing here tests generalisation.'],
    conclusion="The full switch works on one layout.",
    next="Random layouts on a resistive medium (V3, `80f6`).")

PROSE['6d91'] = dict(
    era='mod', title='wave transistor — configuration + modulator',
    verdict="Solved the transistor at step 340 and held 1.0 to step 1510, with firing peaks ≥ 0.84 and silent peaks ≤ 0.05.",
    question="Can a modulator network on a straight A → P wire, with B's gate beside it, implement P = A and not B?",
    results="0.5 (P never fired) until step ~340, then 1.0; coverage settled near 0.59; the learning rate had decayed to 1e-5 by the end.",
    discussion=("A long flat start followed by a jump is typical of these tasks. The design was not pursued: the "
                "switch line (`d75c`, then V3) moved to configuration + run CAs."),
    limits=['A single straight-wire geometry.'],
    conclusion="The modulator approach works on a straight wire.",
    next="None pending.")

# ------------------------------------------------------------------ V3 resistive v14
PROSE['80f6'] = dict(
    era='v3', title='first random-layout switch on the resistive medium',
    verdict="The first V3 run: 2000 steps of curriculum (fixed layout, then random) reached 0.922 on random layouts at step 1990.",
    question="Moving to a resistive medium and random layouts with beacons, can the configuration + run CA learn a position-invariant switch?",
    results=("During the fixed stage (first 1000 steps) random-layout cases stayed at 0.45–0.48. The random stage "
             "lifted it to 0.78 within ~250 steps and to 0.92 by the end; case 11 lagged case 10 throughout (0.86 vs 0.98 at the best checkpoint)."),
    discussion=("The fixed stage taught a layout-specific solution that scored at chance on random layouts, and the "
                "real learning happened in the random stage. It was still improving at step 2000, which is why "
                "`8708` continued it."),
    limits=[],
    conclusion="The random-layout switch is learnable; 2000 steps were not enough to finish.",
    next="Continue on random layouts (`8708`).")
PROSE['8708'] = dict(
    era='v3', title='continuation of 80f6 — reached 0.98, then noisy',
    verdict="Continuing `80f6` with its optimizer, it hit 0.984 at step 50, then swung between 0.84 and 0.96; stopped to restart at a lower learning rate.",
    question="Does continuing `80f6` on random layouts at lr 3e-4 finish the job?",
    results="0.92 at start, 0.984 at step 50, then 0.84–0.96 to step 140.",
    discussion=("The swings after step 50 suggest lr 3e-4 was too high for fine-tuning. Its gen-50 checkpoint "
                "became the starting point for `7fae`."),
    limits=[],
    conclusion="Close, but too noisy at lr 3e-4.",
    next="Lower learning rate (`33da`) and a rescaled decoder (`7fae`).")
PROSE['33da'] = dict(
    era='v3', title='8708 at lr 1e-4 — still noisy',
    verdict="At lr 1e-4 from `8708` gen 100 it peaked at 0.969 (step 170) but still swung 0.85–0.97; stopped to try a decoder rescale.",
    question="Does lowering the learning rate to 1e-4 calm `8708`'s swings?",
    results="0.85–0.97 over 180 steps; case 11 was again the weaker case.",
    discussion="The swings shrank only slightly, pointing at something other than step size — the output decoder's scale, tried next in `7fae`.",
    limits=[],
    conclusion="Learning rate was not the main cause of the noise.",
    next="Rescale the decoder (`7fae`).")
PROSE['7fae'] = dict(
    era='v3', title='V3.0 — decoder ×10 makes the random-layout switch stable',
    verdict="With the output decoder scaled ×10 and lr 1e-4 from `8708` gen 50, it held 0.992 from step 100 to 290; gen 250 is the V3.0 result.",
    question="Was `8708` / `33da`'s instability a decoder-scale problem? Does a ×10 decoder give a stable random-layout switch?",
    results="0.97–0.98 for the first 80 steps, then 0.992 at every evaluation from step 100.",
    discussion=("The decoder rescale removed the swings entirely, so their cause was the output scale, not the "
                "learning rate. The eval suite for gen 250 (below) shows what the switch depends on: removing the "
                "configuration CA, the run CA, B or B's spread drops it to near chance, while run-time θ is unused — "
                "the finding behind the lean architecture."),
    limits=['Long-run, grid-size and threshold results are in the tables; see the paper brief for discussion.'],
    controlled='Several continuations (`f17a`, `d31d`, `cfcb`) test variations from its gen-250 checkpoint.',
    conclusion="The random-layout switch, released as V3.0.",
    next="Drop unused parts (lean, `d626`) and test cost terms (`f17a`, `d31d`, `cfcb`).")
PROSE['f17a'] = dict(
    era='v3', title='7fae + coverage cost — less area, less accuracy',
    verdict="A coverage cost of 0.25 × mean coverage cut coverage from 0.25 to 0.11 but accuracy fell from 0.99 to 0.87–0.95.",
    question="Can the switch run on less of the grid? Add a coverage cost to `7fae` gen 250 and see what it costs in accuracy.",
    results="Coverage 0.25 → 0.107 by step 320; held-out cases 0.992 → 0.945 (low of 0.867 at step 240). The best checkpoint is still gen 1, the unchanged `7fae` weights.",
    discussion=("The cost trades accuracy for area, and case 10 suffered most (0.91 at the end). The weakest firing "
                "peak went to 0.000, so some P outputs were barely firing."),
    limits=['The best checkpoint is the copy of `7fae`, so a fresh test of it measures `7fae`, not this run.'],
    conclusion="At weight 0.25, the coverage cost is too strong.",
    next="A gentler conductance cost (`d31d`).")
PROSE['d31d'] = dict(
    era='v3', title='7fae + conductance cost — cheaper wires, small accuracy loss',
    verdict="A conductance cost (0.1 × mean √(g/g_max)) cut coverage to ~0.15–0.18 and kept 0.992 at gen 200, but drifted to 0.95–0.98 later.",
    question="Instead of penalising coverage, penalise conductance: can the switch use cheaper wires without losing accuracy?",
    results="0.992 at step 200 with coverage 0.184; by step 710, 0.961 with coverage 0.148.",
    discussion=("Gentler than `f17a`'s coverage cost: accuracy held for ~250 steps, then the cost slowly won. Gen 200 "
                "is the useful checkpoint, and the fresh test supports it: 99.3% against `7fae` gen 250's 99.5% "
                "(intervals overlap), with about 25% less coverage."),
    limits=[],
    conclusion="A conductance cost buys ~25% less coverage at little accuracy cost, if training stops early.",
    next="Run the full eval suite on gen 200 to see whether cheaper wires cost robustness.")
PROSE['cfcb'] = dict(
    era='v3', title='7fae + lateral inhibition — 1.0 in 30 steps',
    verdict="Adding conductance-based lateral inhibition (shunt 0.25 × neighbours' activity) reached 1.000 on the training held-out set by step 30 (coverage 0.20), but that does not hold on fresh layouts.",
    question="Does lateral inhibition in the medium sharpen the switch's outputs?",
    results="0.92 at step 1 (the medium change costs some accuracy at first), 0.99 at step 20, 1.000 at steps 30–50; coverage fell to 0.197.",
    discussion=("Inhibition changes the medium, so the start dipped, and the model reached a perfect training "
                "held-out score within 30 steps. **The fresh test does not confirm it:** gen 50 scores 94.4% against "
                "`7fae` gen 250's 99.5%, and case 11 (divert) drops to 88.9%. The 1.000 was the small training "
                "held-out set (128 episodes, also used for checkpoint selection) flattering a checkpoint that was "
                "still adapting to the new medium."),
    limits=['Only 50 steps after changing the medium.'],
    conclusion="With 50 steps of adaptation, lateral inhibition makes the switch worse on fresh layouts, not better.",
    next="Run it longer before judging inhibition, and compare on the fresh test, not the training held-out score.")

# ------------------------------------------------------------------ v17 / v18
PROSE['bb4e'] = dict(
    era='v17', title='shared-B architecture from scratch — reached 0.62',
    verdict="A fresh curriculum run of the shared-B architecture (lr 1e-3) reached only 0.617 at step 420; case 11 lagged (0.52). Kept as the parent of `99cf` and `73ab`.",
    question="Does sharing B's channel weights, without CA decay or run-time θ, learn the random-layout switch from scratch?",
    results="0.15–0.30 during the fixed stage, then 0.05–0.62 in the random stage, which started early after 20 solved steps in a row.",
    discussion="Progress was slow and noisy at lr 1e-3; the run was continued from gen 420 rather than left to finish.",
    limits=[],
    conclusion="Learnable but slow from scratch.",
    next="Continue at lr 3e-4 (`99cf`).")
PROSE['99cf'] = dict(
    era='v17', title='continuation of bb4e — reached 0.98, then dipped',
    verdict="Continuing `bb4e` gen 420 at lr 3e-4, it climbed from 0.61 to 0.977 at step 600, then dipped to 0.80 at step 650, when it was stopped.",
    question="Does continuing the shared-B run at a lower learning rate reach the V3 level?",
    results="0.61 → 0.77 (step 100) → 0.89 (350) → 0.98 (600); 0.80 at 650.",
    discussion="The shared-B architecture reaches the same range as `7fae`, but the late dip repeats the instability seen in `8708`.",
    limits=[],
    conclusion="Shared B works; its gen-600/610 checkpoint is the useful one.",
    next="Stabilise with a conductance cost (`73ab`) or a scalar medium (`361a`).")
PROSE['73ab'] = dict(
    era='v17', title='99cf + conductance cost — 0.992',
    verdict="From `99cf` gen 610 with a conductance cost of 0.1, it reached 0.992 at steps 260–280 with coverage 0.47.",
    question="Does a conductance cost stabilise `99cf` and keep accuracy?",
    results="0.96–0.98 for the first 120 steps, one dip to 0.91 at step 140, then 0.98–0.99; coverage stayed near 0.47.",
    discussion=("Unlike `d31d` the cost did not reduce coverage here (0.45 → 0.47), but training was stable and "
                "ended at the V3 level."),
    limits=[],
    conclusion="Shared B plus conductance cost matches `7fae` on the training held-out set.",
    next="Restore v17 loading in `excitable_ca/routing.py`, then a fresh-seed test of gen 280 against `7fae` gen 250.")
PROSE['361a'] = dict(
    era='v17', title='scalar-conductance medium (v18) — 0.92',
    verdict="Converting `99cf` gen 610 to a scalar-conductance medium with fixed θ, it recovered from 0.39 to 0.922 by step 190.",
    question="Can the switch work with a scalar conductance per cell and fixed θ, read against a path-length deadline?",
    results="0.39 at step 1 (the conversion broke most of the solution) → 0.87 by step 50 → 0.92 at 190; noisy (0.67–0.92).",
    discussion="The simpler medium relearns quickly but stays noisier and lower than the full medium at the point it was stopped.",
    limits=['A planned ramp of the medium (hill_ramp) had not started when the run stopped.'],
    conclusion="The scalar medium is viable but not yet at the V3 level.",
    next="Run it to completion.")
PROSE['f7ff'] = dict(
    era='v17', title='shared-B random-layout run — 1.0 with high coverage',
    verdict="Ran all 2000 steps and reached 1.000 from step 1530, with coverage 0.92 at the best checkpoint.",
    question="Can the shared-B architecture reach a perfect training held-out score over a full 2000-step random-layout run?",
    results="The recorded history starts at step 840 (0.93), dips to 0.47 at step 1110, and is at 1.0 from 1530.",
    discussion=("Perfect accuracy at coverage 0.92 means most of the grid is active, so this is closer to `fa9f`'s "
                "flooding than to a compact switch."),
    limits=['No log and no recorded source, and the history begins at step 840.'],
    conclusion="Accurate but uses almost the whole grid.",
    next="Restore v17 loading, then a fresh-seed test of gen 1950 with a coverage-matched comparison to `7fae`.")

# ------------------------------------------------------------------ lean v15
PROSE['d626'] = dict(
    era='lean', title='lean architecture from scratch — 0.96',
    verdict="A fresh curriculum run of the lean architecture reached 0.961 at step 1480, after leaving chance only in the random stage.",
    question="Without run-time θ and CA decay (unused per `7fae`'s ablations), does the switch still train from scratch?",
    results="0.35–0.40 throughout the fixed stage; the random stage (from step 1000) jumped to 0.83 by 1080 and 0.96 by 1410.",
    discussion="The lean model trains as well as the full one; the weights did the rest in `0be9`.",
    limits=[],
    conclusion="The dropped parts were not needed for training.",
    next="Fine-tune at lr 1e-4 (`0be9`).")
PROSE['0be9'] = dict(
    era='lean', title='lean switch fine-tuned to 0.992',
    verdict="Fine-tuning `d626` at lr 1e-4 reached 0.992 at step 100 and was stopped at that peak; it is the lean result in the paper.",
    question="Does a short low-learning-rate fine-tune take the lean model to the V3 level?",
    results="0.91–0.98 over the first 90 steps, 0.992 at step 100.",
    discussion=("Stopping at a peak of a noisy curve selects on the training held-out set, which is why the "
                "fresh-seed number (below) is lower than 0.992."),
    limits=['Stopped at the peak of the training held-out curve, a selection bias the fresh test corrects.'],
    conclusion="The lean model matches V3 with fewer parts.",
    next="Train for robustness (`a19d`).")
PROSE['a19d'] = dict(
    era='lean', title='0be9 + training noise — degraded to 0.59',
    verdict="Training `0be9` with noise (u σ 0.001, g σ 0.05, 2% dropout) at lr 5e-5 made it worse: 0.992 → 0.594 over 300 steps.",
    question="Does training with small amounts of field and conductance noise make the lean switch robust?",
    results="Steady decline from 0.992 (step 1) through 0.74 (step 60) to 0.594 (step 300); case 11 fell to 0.39.",
    discussion=("The noise was more than the model could absorb at this learning rate, and it never recovered. The "
                "best checkpoint is gen 1, which is `0be9` unchanged."),
    limits=['The best checkpoint is the copy of `0be9`, so its fresh test measures `0be9`, not this run.'],
    conclusion="This noise level damages the switch rather than hardening it.",
    next="Smaller noise, or a noise curriculum starting near zero.")
PROSE['174a'] = dict(
    era='lean', title='lean switch on 96×96 — 0.99 at gen 1510',
    verdict="A 96×96 curriculum run of the lean model reached 0.992 at gen 1510 (0.984 at 1580).",
    question="Does the lean switch train on a 96×96 grid, where routes are longer?",
    results="0.59–0.69 in the fixed stage; the random stage climbed from 0.76 (step 1040) to 0.95 (1330) and 0.99 (1510).",
    discussion=("The larger grid trains too. The eval suite (below) shows the same dependencies as `7fae`, a drop at "
                "128×128, and strong sensitivity to field noise (u noise of 0.005 already halves it)."),
    limits=['Gen 1510 was picked by the training held-out set; gen 1550 scores lower on the fresh test.'],
    controlled='Compared with `7fae` / `0be9` through the same eval suite.',
    conclusion="The lean switch scales to 96×96.",
    next="Train on several grid sizes, and a robustness curriculum.")

# ------------------------------------------------------------------ leaky v16
PROSE['c4ca'] = dict(
    era='leaky', title='leaky CA from scratch — stuck at 0.34 in the fixed stage',
    verdict="After 500 steps of the fixed-layout stage it scored 0.336 on random layouts (1.6% of layouts solved). Kept as the parent of `515b`, which reached 98.4%.",
    question="Does the leaky-CA architecture (v16) train with the default curriculum?",
    results="Training loss reached 0.006 with every training case right, while random-layout held-out stayed at 0.27–0.36.",
    discussion="It solved the one fixed layout, not the switch, the same pattern as every curriculum run's fixed stage.",
    limits=[],
    conclusion="The fixed stage alone does not generalise.",
    next="Switch to random layouts from gen 500 — done in `515b`.")
PROSE['2977'] = dict(
    era='leaky', title='one-step warm start from 515b gen 540',
    verdict="A single step from `515b` gen 540: 1.000 on the training held-out set, unchanged from its parent.",
    question="A check that `515b` gen 540 resumes cleanly.",
    results="One step, one checkpoint, identical metrics to the parent.",
    discussion="Nothing was learned; this is a copy of `515b` gen 540.",
    limits=['A single step: the fresh test measures `515b` gen 540.'],
    conclusion="Resume works.",
    next="None.")
PROSE['960a'] = dict(
    era='leaky', title='one-step curriculum restart from 2977',
    verdict="A single step of curriculum training from `2977`: 1.000 on the training held-out set, unchanged.",
    question="A check that a curriculum run can start from a random-layout solution.",
    results="One step, one checkpoint, identical metrics to the parent.",
    discussion="Nothing was learned; this is `515b` gen 540 again.",
    limits=['A single step.'],
    conclusion="Restart works.",
    next="None.")


# ------------------------------------------------------------------ failures that taught something (restored 2026-12-16)
# Each of these failed, and the failure is what changed the next design. Written from the job file, log and session notes.
ERAS['v3pre'] = dict(
    name='V3 — random layouts, first tries on the excitable medium', metric='accuracy', milestones=True, evaluable=False,
    methods=("The V2 switch architectures on the 64×64 excitable medium, now trained on random layouts: A, B and P (and "
             "S) are placed anywhere, keeping layouts where the trip fits in the 96-tick run."),
    test="**Test set.** 32 random solvable layouts × the four cases (128 episodes).")
ERAS['grossberg'] = dict(
    name='Center–surround switch (v20 / v21)', metric='cases', milestones=True, evaluable=False,
    methods=("The configuration network is replaced by a circuit modelled on on-center, off-surround (Grossberg-style "
             "shunting) wiring, with A and B sharing one channel (`config_grossberg_shared_channel_v21`), on the "
             "resistive medium of V3."),
    test=V3_TEST)

FIELD_EARLY = ("A small residual neural CA on a 24-cell anode / cathode / anode strip is trained to drive the output to "
               "(a − b)/2 for input potentials a and b.")
_X = dict
PROSE.update({
    '310e': _X(era='field', name='Field adder · does nothing',
        title='field adder — loses to a field that does nothing',
        era_methods=FIELD_EARLY + " Loss: squared error at the final cathode tick only; 14 ticks, 100 steps.",
        era_test="**Test set.** The run's own scoring set, on which a silent field (all zeros) scores 0.588.",
        verdict="Never beat a field that does nothing: its best score was 0.579, against 0.588 for a silent field.",
        question="Can a CA learn (a − b)/2 when it is only scored on the final tick?",
        results="The score rose from 0.563 to 0.579 by step 25 and stayed flat to step 100; squared error stayed at 0.32.",
        discussion=("Scoring only the last tick leaves an easy way out: output roughly nothing. A silent field already "
                    "scores 0.588 here, and the run never found anything better."),
        conclusion="The task needs a signal that rewards responding to the inputs, not just landing near the answer.",
        next="Score every tick and compare against the silent field explicitly (`a268`)."),
    'a268': _X(era='field', name='Field adder · copies silence',
        title='field adder — matches the silent field exactly',
        era_methods=FIELD_EARLY + " Loss: squared error over all ticks, 8 random (a, b) pairs per step; curriculum on the gap between inputs.",
        era_test="**Test set.** 32 fixed random pairs (seed 20241202); a silent field scores 0.621.",
        verdict="Matched a silent field exactly (0.622 against 0.621): it learned to output a near-constant.",
        question="With every tick scored and random input pairs, does the field start to respond to a and b?",
        results="The score sat at 0.612–0.622 for all 100 steps, never clearly above the silent field's 0.621.",
        discussion=("The loss is lowest, on average, for a field that ignores its inputs, so that is what it learned. "
                    "Nothing in the loss rewarded a change in the output when an input changed."),
        conclusion="Squared error alone does not make the field listen to its inputs.",
        next="Add a sensitivity term that rewards the output moving +½ with a and −½ with b (`f0e7`)."),
    'f0e7': _X(era='field', name='Field adder · first to respond',
        title='field adder — a sensitivity term makes it respond',
        era_methods=FIELD_EARLY + " Loss: squared error over ticks + 2 × a sensitivity term (finite differences of the output with respect to a and b).",
        era_test="**Test set.** 32 fixed random pairs (seed 20241202); a silent field scores 0.621.",
        verdict="The first field that clearly responds: 0.889 against 0.621 for a silent field, with sensitivities +0.32 / −0.34 (target ±0.5).",
        question="Does rewarding sensitivity to each input get the field past the silent solution?",
        results="Flat near 0.62 for ~90 steps, then a climb to 0.889 by step 198; squared error fell from 0.22 to 0.023.",
        discussion="The sensitivity term broke the tie in favour of fields that react, and the field then learned to add.",
        conclusion="Rewarding the response to each input, not just the final value, is what the task needed.",
        next="A smoother trajectory loss (PID) on a harder test set (`87cb`)."),
    '87cb': _X(era='field', name='Field adder · hears only B',
        title='field adder — follows one input and ignores the other',
        era_methods=FIELD_EARLY + " Loss: PID trajectory term (1, 0.5, 1) over ticks + 2 × sensitivity.",
        era_test=("**Test set.** 32 fixed random pairs (seed 20241202), harder version: a silent field scores 0.772. "
                  "Sensitivities dC/dA and dC/dB should approach +0.5 and −0.5."),
        verdict="Reached 0.853 by following B alone: its response to A stayed at 0.000 while B's reached −0.59.",
        question="Does the smoother PID loss give a better adder on the harder test set?",
        results="Best 0.853 at step 54; at the end dC/dA = +0.000 and dC/dB = −0.590.",
        discussion=("Half the answer is easy: track −b/2 and ignore a. The two sensitivity gradients were not balanced, "
                    "so the larger one won and A's path never formed."),
        conclusion="Both inputs need equal pull during training, or the field learns only one.",
        next="Balance the two inputs' gradients (`27b0`, which reached 0.925)."),
    '97b0': _X(era='mux', name='Multiplexer · never routed',
        title='packet multiplexer — fixed gate schedule routes nothing',
        era_methods=("A CA steers packets on a fixed excitable medium (5-tick refractory period) to output C1 or C2 "
                     "chosen by a control input S. Here the gate follows a fixed schedule (−0.20 → +0.08 over 50 steps) "
                     "instead of being steered by gradients."),
        verdict="Never routed a pulse: route accuracy stayed at 0 for all 200 steps.",
        question="Can the multiplexer learn with a hand-set gate schedule?",
        results="Accuracy 0.500 and route accuracy 0.000 at every step, the same as a silent grid.",
        discussion="With the gate on a fixed timetable, no packet ever reached either output, so there was nothing to learn from.",
        conclusion="The gate has to be learned along with the routing.",
        next="Let gradients steer the gate (`3cb2`, solved by step 39)."),
    '1fcc': _X(era='xor', name='XOR · stuck as OR',
        title='packet XOR — the medium stays an OR gate',
        era_methods=("Packets on a fixed excitable medium, with a learned CA between inputs A, B and output C "
                     "(world 24, 22-tick horizon)."),
        era_test="**Test set.** 32 balanced pairs (seed 20241202). Silent = 0.500, OR = 0.750, XOR = 1.000.",
        verdict="Stayed an OR gate for all 200 steps: 00, 10 and 01 right, and 11 always fired.",
        question="Can a learned CA on an excitable medium make two packets cancel, so that A and B together give no output?",
        results="0.750 from step 1 to 200, with case 11 wrong throughout.",
        discussion=("Waves on an excitable medium add like OR for free: either input lights the output. Cancelling two "
                    "waves needs the CA to do something active, and this setup never found it."),
        conclusion="'Both on means off' is the hard part of XOR here.",
        next="A larger learned CA over the whole grid (`4deb`)."),
    '4deb': _X(era='xor', name='XOR · all or nothing',
        title='learned-CA XOR — stuck at 50% for 4,300 steps',
        era_methods="A 64×64 learned CA (hidden 16, 64-tick unroll) on an excitable medium, with A and B at random positions.",
        verdict="Stuck at 50% for 4,300 steps, flipping between 'P never fires' and 'P always fires'.",
        question="Given thousands of steps, does a larger learned CA find XOR?",
        results="Accuracy 0.500 at every check from step 1 to 4,300 of 6,250; the loss stayed at ~2.0.",
        discussion=("The output only ever took the two trivial states, each worth 50%. Length of training did not help: "
                    "the signal for 'fire for one input but not two' never appeared."),
        limits=["Recorded as running, but no process is alive: it was stopped without updating its status."],
        conclusion="Training longer was not the fix; how the output is read and scored had to change.",
        next="Score the output port directly and in the final ticks (`65cd`)."),
    '65cd': _X(era='xor', name='XOR · back to OR',
        title='learned-CA XOR — scoring the last ticks settles on OR',
        era_methods="As `4deb`, with A, B and P at random positions, the output read directly from the CA state and scored on ticks 62–63 only.",
        verdict="Settled on OR (75%) by step 70 and stayed there to step 610.",
        question="Does scoring the output port at the end of the episode get past all-or-nothing?",
        results="0.500 → 0.750 by step 70; flat at 0.750 with case 11 wrong to step 610.",
        discussion="It escaped the all-or-nothing trap but landed on the next easy answer, OR, and stayed.",
        conclusion="Progress, but the readout still made OR the easiest thing to learn.",
        next="Read the output's logits directly (`3afb`)."),
    '3afb': _X(era='xor', name='XOR · first past OR',
        title='learned-CA XOR — direct logits get past OR',
        era_methods="As `65cd`, but the output is read as logits directly rather than through the CA's state.",
        verdict="The first run to beat OR: 81% at step 160, with the both-on case partly right.",
        question="Does reading the output's logits directly let the CA learn the 11 case?",
        results="Dipped to 0.34 early, then climbed to 0.812 by step 160, when it was stopped; case 11 at 0.38–0.62.",
        discussion="With the direct readout the 11 case started to move, which no earlier setup had managed.",
        conclusion="The readout was the bottleneck.",
        next="Score full-grid logits (`8706`, which solved XOR by step 90)."),
    'f3da': _X(era='router', name='OR router · squeezed too hard',
        title='waveguide OR router — squeezing the wire kills the signal',
        verdict="Held 100% only while lighting the whole grid; when the pressure to light less took hold, accuracy fell to 34% at 4% coverage.",
        question="Can a coverage penalty narrow a flooded grid down to a wire without losing the signal?",
        results=("Accuracy 1.0 with coverage 1.0 to step ~550, then a crash to 0.34 with coverage 0.04 at step 660, "
                 "recovering only to 0.53 by step 880."),
        discussion="The penalty pushed coverage down faster than the CA could form paths, so the routes broke instead of narrowing.",
        conclusion="Coverage has to come down only while the answers stay right.",
        next="Gate the coverage pressure on correct arrivals (the λ in `4873`), which reached 30% and then 14% coverage."),
    'db20': _X(era='router', name='Wire XOR · cannot cancel',
        title='single-CA wire XOR — quieting one case quiets them all',
        era_methods=("The waveguide router's single CA (`single_ca_v3`) asked for XOR instead of OR: P must fire for A or "
                     "B alone and stay silent when both arrive. Rollback to the last good checkpoint after regressions."),
        verdict="Could not make 'both on' cancel: every change that quieted P for 11 quieted it for 10 and 01 too, so it stayed at 75%.",
        question="Can the same wire-laying CA learn XOR?",
        results=("75% from the start; at step 110 it silenced P for 11 but also for 10 and 01, rollback undid this four "
                 "times and cut the learning rate 16×, and by step 350 P's peak for 11 had only fallen from 0.957 to 0.955 (target ≤ 0.05)."),
        discussion=("A fixed wire carries both waves the same way, so anything that blocks the pair blocks each one. "
                    "Telling 'one wave' from 'two waves' needs something that acts while the waves run."),
        conclusion="A wire laid in advance can do OR but not XOR.",
        next="A second network that adjusts the wire during the run (the tunable transistor, `6d91`)."),
    'f9b5': _X(era='mod', name='Transistor · works one way',
        title='tunable transistor on random layouts — direction-dependent',
        verdict="On random layouts it kept B away from P almost everywhere, but A reached P in only about half of them, and which half depended on direction.",
        question="Does the tunable transistor work when A, B and P are placed anywhere?",
        results=("Held-out accuracy hovered near 0.86 from step ~290. Of 16 test layouts, 7 were fully solved, 8 had A "
                 "never reaching P and 1 let B leak; solved layouts had A→P pointing down-left or down-right."),
        discussion="It learned a wire that grows well in some directions and not others: a bias of the learned growth, not a general rule.",
        conclusion="The fixed-layout solution does not generalise to arbitrary geometry.",
        next="Find why the second network stopped learning (`29ad`)."),
    '29ad': _X(era='mod', name='Transistor · told to do nothing',
        title='tunable transistor — a penalty silences the second network',
        verdict="Slid back to 'P always silent' within 30 steps; a penalty against idle drift made up about 94% of the second network's training signal.",
        question="Does weighting the cases fix the slide towards 'always silent'?",
        results=("Balanced accuracy fell from 0.661 to 0.516 in 30 steps (case 10 down to 0.06). A gradient check on step "
                  "150: gradient into the second network was 8.6 with the drift penalty and 0.53 without it."),
        discussion=("The drift penalty was meant to stop the network acting when no waves are present, but its inputs "
                    "are never zero after warm-up, so the penalty fought every change. The rollback also could not fire: "
                    "its 0.35 threshold was too wide for balanced accuracy, where 'always silent' scores 0.5."),
        conclusion="A loss term written for an earlier design was the main thing the network was learning.",
        next="Drop the drift penalty and set the rollback threshold to ~0.1 on the balanced scale."),
    '12b1': _X(era='mod', name='Transistor · gradients blow up',
        title='tunable transistor — exploding gradients',
        verdict="Did not train: its gradients were about ten million times too large, compounding over the long chain of ticks.",
        question="Why does the smooth configuration + modulator design not learn at all?",
        results=("Measured on the step-100 checkpoint: gradient size 1.2 × 10⁷ in the configuration CA and 2.2 × 10⁶ in the "
                 "θ head at surrogate height 1.0, against 0.02–0.4 at heights 0.3–0.5."),
        discussion=("Each cell passes gradient to four neighbours, scaled by conductance (~0.65) times the surrogate slope "
                    "(up to 1): up to ~2.6× per tick, compounded over 128 warm-up ticks and the run."),
        conclusion="The surrogate slope must be damped for gradients through long wave chains to be usable.",
        next="Surrogate height 0.3 (the next run trained at sane gradient sizes)."),
    '7138': _X(era='v3pre', name='Random layouts · one-layout habit',
        title='random layouts from the solved fixed-layout transistor',
        verdict="The solved one-layout transistor did not carry over: on new layouts A reached P in only 9% of them, and within 80 steps the medium went silent.",
        question="Does the fixed-layout transistor (`4072`) work, or quickly adapt, on random layouts?",
        results="At the start A reached P in 9% of layouts; by step 80 coverage was 0.003 and it stayed flat at 75% / balanced 0.50.",
        discussion="It had learned a timed gate tuned to one geometry, and adapting it to many geometries collapsed the medium.",
        conclusion="Random layouts need their own training, not a fine-tune of a one-layout solution.",
        next="Move the ports gradually (`8125`)."),
    '8125': _X(era='v3pre', name='Random layouts · medium goes dark',
        title='layout curriculum on the excitable medium',
        verdict="Starting from the solved switch and moving the ports a little at a time still failed: the medium went silent and solved no layouts in 310 steps.",
        question="Starting from the solved switch (`d75c`), does moving the ports gradually let it reach random layouts?",
        results="Coverage fell to 0.004 and stayed there; held-out layouts solved: 0 at every check.",
        discussion="On the excitable medium the trained wiring was brittle: small changes in geometry tipped it into a dead grid.",
        conclusion="The excitable medium was the obstacle, which is why it was replaced by a resistive one.",
        next="The resistive medium (V3, `80f6`)."),
    '1810': _X(era='v3', name='One layout by heart',
        title='resistive switch — perfect on its training layout, not on new ones',
        verdict="Learned its one training layout perfectly (100%) but solved none of the new layouts (56% of cases right).",
        question="On the resistive medium, does mastering one fixed layout first carry over to random layouts?",
        results="Training accuracy reached 1.000; on random held-out layouts 0.56 of cases and 0 layouts fully right at step 530.",
        discussion="It memorised the one geometry. A fixed-layout stage helps only if the random stage follows soon enough.",
        conclusion="A curriculum must move on to random layouts; staying on one layout teaches it by heart.",
        next="A curriculum that advances to random layouts (`80f6`)."),
    'cbc4': _X(era='v17', name='Scalar medium · from scratch',
        title='scalar-conductance switch from scratch',
        verdict="From scratch, the scalar-conductance version peaked at 59% of cases (19% of layouts); the same medium reached 92% when converted from a trained switch (`361a`).",
        question="Can the simpler medium, with one conductance per cell, learn the switch from scratch?",
        results="Best 0.594 of cases at step 290 (19% of layouts), after the curriculum moved to random layouts.",
        discussion="The simpler medium can hold a switch, as `361a` shows, but finding one from scratch was much harder.",
        conclusion="For this medium a warm start mattered more than the architecture.",
        next="Convert a trained switch instead (`361a`)."),
    '3ea3': _X(era='leaky', name='Fading memory · no first stage',
        title='fading-memory switch on random layouts from scratch',
        verdict="Trained on random layouts from the start, it solved nothing in 470 steps.",
        question="Can the fading-memory design skip the fixed-layout stage and learn random layouts directly?",
        results="0% of cases and 0 layouts at every check to step 470; coverage ~0.25 with P and S both quiet.",
        discussion="Without a first stage on one layout it never found any working route to build on.",
        limits=["Recorded as running, but no process is alive: it was stopped without updating its status."],
        conclusion="The fixed-layout first stage is what gets this design going (`c4ca` → `515b`).",
        next="Warm-start from a fixed-layout run (`515b`, 98.4%)."),
    'd9b6': _X(era='grossberg', name='Center–surround · one layout',
        title='center–surround switch on a fixed layout',
        verdict="Solved its one training layout (100%) but got only 19% of cases right on new layouts.",
        question="Can center–surround wiring, with fewer learned parts, do the switch?",
        results="Training accuracy 1.000 by step ~300; random held-out: 0.19 of cases, 2% of layouts.",
        discussion="It can switch on one layout, so the wiring is capable; whether it generalises is the next question.",
        conclusion="Works on one layout.",
        next="Train on random layouts from this checkpoint (`88c9`)."),
    '88c9': _X(era='grossberg', name='Center–surround · random layouts',
        title='center–surround switch on random layouts',
        verdict="2,000 steps on random layouts never got past 20% of cases (3% of layouts).",
        question="Starting from the solved fixed-layout circuit (`d9b6`), does it learn random layouts?",
        results="Best 0.195 of cases (3.1% of layouts) at step 1; 0.023 at step 2,000.",
        discussion="The hand-shaped wiring did not adapt to new geometry; the learned configuration CA of V3 did.",
        conclusion="Center–surround wiring alone is not enough for random layouts.",
        next="Back to the learned configuration CA (V3 lean, `d626`)."),
})
