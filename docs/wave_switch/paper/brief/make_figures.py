#!/usr/bin/env python3
"""Build the brief's figures and numbers macro file from the saved evaluation reports in data/.

    python3 paper/brief/make_figures.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "..", "..", "data")  # the repository's data/ (this is docs/wave_switch/paper/brief/)
TAG = "7fae_gen250"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})
FULL = "#1f5fa8"
GREY = "#555555"
C10 = "#1f5fa8"
C11 = "#c0602a"


def load(name):
    with open(os.path.join(DATA, name)) as f:
        return json.load(f)


ABLATIONS = [
    ("Full model", f"eval_{TAG}.json"),
    ("Configuration CA off", f"eval_{TAG}_ablate.json"),
    ("Run CA off", f"eval_{TAG}_ablate_run.json"),
    ("B signal off", f"eval_{TAG}_ablate_b.json"),
    ("B spread blocked", f"eval_{TAG}_ablate_b-spread.json"),
    ("Run conductance corrections off", f"eval_{TAG}_ablate_run-g.json"),
    ("Run damping corrections off", f"eval_{TAG}_ablate_run-theta.json"),
    ("Baseline damping flat", f"eval_{TAG}_ablate_cfg-theta.json"),
    ("Decay $\\alpha$ set to 0", f"eval_{TAG}_ablate_decay.json"),
]


def fig_ablations():
    rows = [(name, load(f)) for name, f in ABLATIONS]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
    for ax, key, title in ((axes[0], "case10", "Case 10: A only, P should be active"),
                           (axes[1], "case11", "Case 11: A and B, S should be active")):
        for i, (name, r) in enumerate(rows):
            p, lo, hi = r[key]
            color = FULL if i == 0 else GREY
            ax.plot([lo, hi], [i, i], color=color, lw=1.6)
            ax.plot(p, i, "o", color=color, ms=4)
            ax.text(p + (-0.03 if p > 0.85 else 0.03), i - 0.32, f"{p:.3f}",
                    ha="right" if p > 0.85 else "left", va="center", fontsize=6.5, color=color)
        ax.set_xlim(-0.02, 1.02)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.grid(axis="x", color="#dddddd", lw=0.6)
        ax.set_title(title, loc="left")
        ax.set_xlabel("fraction of episodes right (95% Wilson CI)")
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([n for n, _ in rows])
    axes[0].invert_yaxis()
    axes[0].tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_ablations.pdf"))
    plt.close(fig)
    return rows


def fig_limits():
    full = load(f"eval_{TAG}.json")
    per_tick = load(f"gen_{TAG.split('_')[0]}_long_pertick.json")
    radii = [4, 8, 16, 24]
    rad = [load(f"eval_{TAG}_bradius{r}.json") for r in radii]
    grids = [(48, load("gen_7fae_grid48.json")), (64, full), (96, load("gen_7fae_grid96.json")),
             (128, load("gen_7fae_grid128.json"))]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.55))

    ax = axes[0]
    ticks = [t for t, _, _ in per_tick]
    ax.axvspan(0, 96, color="#eeeeee", lw=0)
    ax.plot(ticks, [a for _, a, _ in per_tick], color=C10, lw=1.4, label="case 10")
    ax.plot(ticks, [b for _, _, b in per_tick], color=C11, lw=1.4, label="case 11")
    ax.text(6, 0.85, "trained\nwindow", ha="left", va="center", fontsize=6.5, color=GREY)
    ax.set_xlim(0, ticks[-1])
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("run tick")
    ax.set_ylabel("right at this tick")
    ax.set_title("(a) Running past 96 ticks", loc="left")
    ax.legend(frameon=False, loc="center right", handlelength=1.2, bbox_to_anchor=(1.0, 0.55))

    ax = axes[1]
    labels = [str(r) for r in radii] + ["all"]
    c11 = [r["case11"] for r in rad] + [full["case11"]]
    xs = range(len(labels))
    ax.bar(xs, [c[0] for c in c11], color=C11, width=0.6)
    ax.errorbar(xs, [c[0] for c in c11], yerr=[[c[0] - c[1] for c in c11], [c[2] - c[0] for c in c11]],
                fmt="none", ecolor="#333333", lw=0.8, capsize=2)
    for x, c in zip(xs, c11):
        ax.text(x, c[2] + 0.03, f"{c[0]:.2f}", ha="center", fontsize=6.5)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("B may spread within (cells)")
    ax.set_ylabel("case 11 right")
    ax.set_title("(b) Limiting B's flood", loc="left")

    ax = axes[2]
    xs = range(len(grids))
    w = 0.38
    ax.bar([x - w / 2 for x in xs], [g["case10"][0] for _, g in grids], width=w, color=C10, label="case 10")
    ax.bar([x + w / 2 for x in xs], [g["case11"][0] for _, g in grids], width=w, color=C11, label="case 11")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"{s}" + ("*" if s == 64 else "") for s, _ in grids])
    ax.set_ylim(0, 1.3)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel("grid side (* = trained)")
    ax.set_ylabel("fraction right")
    ax.set_title("(c) Other grid sizes", loc="left")
    ax.legend(frameon=False, loc="upper center", ncol=2)

    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(HERE, "fig_limits.pdf"))
    plt.close(fig)
    return rad, grids


def ci(t):
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def write_numbers(rows, rad, grids):
    full = rows[0][1]
    thr = load("gen_7fae_threshold.json")["by_threshold"]
    lines = [
        "% Generated by make_figures.py from data/*.json; do not edit by hand.",
        f"\\newcommand{{\\NEpisodes}}{{{full['n_episodes']:,}}}",
        f"\\newcommand{{\\NLayouts}}{{{full['n_episodes'] // 2:,}}}",
        f"\\newcommand{{\\FullCases}}{{{ci(full['cases'])}}}",
        f"\\newcommand{{\\FullTen}}{{{full['case10'][0]:.3f}}}",
        f"\\newcommand{{\\FullEleven}}{{{full['case11'][0]:.3f}}}",
        f"\\newcommand{{\\FullLayouts}}{{{full['layouts_solved'][0]:.3f}}}",
        f"\\newcommand{{\\PeakOnMedian}}{{{full['peak_on']['median']:.2f}}}",
        f"\\newcommand{{\\PeakOffPninetyfive}}{{{full['peak_off']['p95']:.2f}}}",
        f"\\newcommand{{\\ThrLowCases}}{{{min(thr[k]['cases'][0] for k in ('0.05', '0.075', '0.1', '0.15', '0.2')):.3f}}}",
        f"\\newcommand{{\\GridFortyEight}}{{{grids[0][1]['cases'][0]:.3f}}}",
        f"\\newcommand{{\\GridNinetySix}}{{{grids[2][1]['cases'][0]:.3f}}}",
        f"\\newcommand{{\\GridOneTwentyEight}}{{{grids[3][1]['cases'][0]:.3f}}}",
        f"\\newcommand{{\\RadTwentyFour}}{{{rad[3]['case11'][0]:.2f}}}",
    ]
    table = []
    notes = {
        "Configuration CA off": "the configuration phase is required",
        "Run CA off": "diverting requires the run CA",
        "B signal off": "diverting requires B's run-time input",
        "B spread blocked": "diverting requires B's potential to spread",
        "Run conductance corrections off": "diverting requires these corrections",
        "Run damping corrections off": "not required for accuracy",
        "Baseline damping flat": "configured damping contributes to diverting",
        "Decay $\\alpha$ set to 0": "not required for accuracy",
    }
    for name, r in rows:
        note = notes.get(name, "---")
        table.append(f"{name} & {r['case10'][0]:.3f} & {r['case11'][0]:.3f} & {r['cases'][0]:.3f} & "
                     f"{r['layouts_solved'][0]:.3f} & {note} \\\\")
    with open(os.path.join(HERE, "numbers.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(HERE, "ablation_table.tex"), "w") as f:
        f.write("% Generated by make_figures.py from data/*.json; do not edit by hand.\n")
        f.write("\\begin{tabularx}{\\linewidth}{@{}lccccX@{}}\n\\toprule\n"
                "Condition & Case 10 & Case 11 & Episodes & Layouts & What it shows \\\\\n\\midrule\n")
        f.write("\n".join(table) + "\n\\bottomrule\n\\end{tabularx}\n")


if __name__ == "__main__":
    rows = fig_ablations()
    rad, grids = fig_limits()
    write_numbers(rows, rad, grids)
    print("wrote fig_ablations.pdf, fig_limits.pdf, numbers.tex, ablation_table.tex")
