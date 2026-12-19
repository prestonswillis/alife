#!/usr/bin/env python3
"""Rebuild numbers.tex, ablation_table.tex, robust_table.tex, and fig_limits.pdf from 174a evals."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..", "..")  # the repository (this is docs/wave_switch/paper/<paper>/)
DATA = os.path.join(ROOT, "data")
BRIEF = os.path.join(HERE, "..", "brief")
TAG = "174a"

C10, C11, GREY = "#1f5fa8", "#c0602a", "#555555"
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


def load(name):
    with open(os.path.join(DATA, name)) as f:
        return json.load(f)


def ci(t):
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def f3(t):
    return f"{t[0]:.3f}"


ABLATIONS = [
    ("Full model", f"eval_{TAG}_fresh.json", "lean $96{\\times}96$: no run $\\Delta\\theta$, no CA decay"),
    ("Configuration CA off", f"eval_{TAG}_ablate.json", "the configuration phase is required"),
    ("Run CA off", f"eval_{TAG}_ablate_run.json", "diverting requires the run CA"),
    ("B signal off", f"eval_{TAG}_ablate_b.json", "diverting requires B's run-time input"),
    ("B spread blocked", f"eval_{TAG}_ablate_b-spread.json", "diverting requires B's potential to spread"),
    ("Run conductance corrections off", f"eval_{TAG}_ablate_run-g.json", "diverting requires these corrections"),
    ("Run damping corrections off", f"eval_{TAG}_ablate_run-theta.json", "already removed from training (no-op)"),
    ("Baseline damping flat", f"eval_{TAG}_ablate_cfg-theta.json", "configured damping is required for diverting"),
]


def write_ablation_table():
    lines = [
        f"% Generated for lean {TAG} from data/eval_{TAG}_*.json",
        r"\begin{tabularx}{\linewidth}{@{}lccccX@{}}",
        r"\toprule",
        r"Condition & Case 10 & Case 11 & Episodes & Layouts & What it shows \\",
        r"\midrule",
    ]
    for name, fname, note in ABLATIONS:
        r = load(fname)
        lines.append(
            f"{name} & {f3(r['case10'])} & {f3(r['case11'])} & {f3(r['cases'])} & "
            f"{f3(r['layouts_solved'])} & {note} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabularx}", ""]
    text = "\n".join(lines)
    for path in (os.path.join(HERE, "ablation_table.tex"), os.path.join(BRIEF, "ablation_table.tex")):
        # write through symlink target if needed
        with open(path, "w") as f:
            f.write(text)
    print("wrote ablation_table.tex")


def write_robust_table():
    rob = load(f"eval_{TAG}_robust.json")
    # expect structure with named conditions
    def row(label, key):
        r = rob[key] if key in rob else rob["conditions"][key]
        return (
            f"{label} & {f3(r['case10'])} & {f3(r['case11'])} & {f3(r['cases'])} & "
            f"{f3(r['layouts_solved'])} \\\\"
        )

    # Discover keys
    keys = list(rob.keys())
    print("robust keys", keys[:30])
    conds = rob.get("conditions") or rob.get("results") or rob
    # Prefer ordered known names from prior table
    order = [
        ("Baseline (same 256 episodes)", "baseline"),
        (r"$u$ noise $\sigma=0.005$ / tick", "u_noise_0.005"),
        (r"$u$ noise $\sigma=0.01$ / tick", "u_noise_0.01"),
        (r"$u$ noise $\sigma\geq0.02$ / tick", "u_noise_0.02"),
        (r"$g$ noise $\sigma=0.05$ (mult.)", "g_noise_0.05"),
        (r"$g$ noise $\sigma=0.10$ (mult.)", "g_noise_0.10"),
        (r"$g$ noise $\sigma=0.20$ (mult.)", "g_noise_0.20"),
        (r"$g$ dropout 5\% of cells", "g_dropout_0.05"),
        (r"$g$ dropout 10\% of cells", "g_dropout_0.10"),
        (r"$g$ dropout 25\% of cells", "g_dropout_0.25"),
        (r"$g$ dropout 50\% of cells", "g_dropout_0.50"),
        (r"Lesion $R{=}6$ at tick 32 on $A{\to}P$", "damage_r6_t32"),
        (r"Lesion $R{=}8$ at tick 32 on $A{\to}P$", "damage_r8_t32"),
        (r"Lesion $R{=}12$ at tick 32 on $A{\to}P$", "damage_r12_t32"),
    ]
    body = []
    if isinstance(conds, dict) and "baseline" in conds:
        body.append(row("Baseline (same 256 episodes)", "baseline"))
        body.append(r"\midrule")
        for lab, key in order[1:4]:
            if key in conds:
                body.append(row(lab, key))
        # If 0.02 is dead, treat as σ≥0.02 (paper row); keep raw key label if non-zero later edited
        if "u_noise_0.02" in conds and conds["u_noise_0.02"]["cases"][0] == 0.0:
            body[-1] = row(r"$u$ noise $\sigma\geq0.02$ / tick", "u_noise_0.02")
        body.append(r"\midrule")
        for lab, key in order[4:7]:
            if key in conds:
                body.append(row(lab, key))
        body.append(r"\midrule")
        for lab, key in order[7:11]:
            if key in conds:
                body.append(row(lab, key))
        body.append(r"\midrule")
        for lab, key in order[11:]:
            if key in conds:
                body.append(row(lab, key))
        if "damage_r8_t16" in conds and "damage_r8_t48" in conds:
            a, b = conds["damage_r8_t16"], conds["damage_r8_t48"]
            body.append(
                rf"Lesion $R{{=}}8$ at tick 16 / 48 & {f3(a['case10'])} / {f3(b['case10'])} & "
                rf"{f3(a['case11'])} / {f3(b['case11'])} & {f3(a['cases'])} / {f3(b['cases'])} & "
                rf"{f3(a['layouts_solved'])} / {f3(b['layouts_solved'])} \\"
            )
    else:
        # write a temporary dump for manual fix
        open(os.path.join(DATA, f"eval_{TAG}_robust_keys.json"), "w").write(json.dumps(rob, indent=2)[:4000])
        raise SystemExit(f"unexpected robust json structure; keys={keys}")

    text = "\n".join([
        r"\begin{tabularx}{\linewidth}{@{}lcccc@{}}",
        r"\toprule",
        r"Condition & Case 10 & Case 11 & Episodes & Layouts \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabularx}",
        "",
    ])
    with open(os.path.join(HERE, "robust_table.tex"), "w") as f:
        f.write(text)
    print("wrote robust_table.tex")


def write_numbers():
    full = load(f"eval_{TAG}_fresh.json")
    thr = load(f"gen_{TAG}_threshold.json")
    by_thr = thr["by_threshold"]
    thr_low = min(by_thr[k]["cases"][0] for k in ("0.05", "0.075", "0.1", "0.15", "0.2"))
    g48 = load(f"gen_{TAG}_grid48.json")
    g64 = load(f"gen_{TAG}_grid64.json")
    g96 = load(f"gen_{TAG}_grid96.json")
    g128 = load(f"gen_{TAG}_grid128.json")
    # zero-shot from 0be9 for comparison in fig still used? numbers for paper main = 174a
    g96_zs = load("gen_0be9_grid96.json")
    rad24 = load(f"eval_{TAG}_bradius24.json")
    lines = [
        f"% Generated for lean {TAG} from data/eval_{TAG}_*.json",
        f"\\newcommand{{\\NEpisodes}}{{{full['n_episodes']:,}}}",
        f"\\newcommand{{\\NLayouts}}{{{full['n_episodes'] // 2:,}}}",
        f"\\newcommand{{\\FullCases}}{{{ci(full['cases'])}}}",
        f"\\newcommand{{\\FullTen}}{{{full['case10'][0]:.3f}}}",
        f"\\newcommand{{\\FullEleven}}{{{full['case11'][0]:.3f}}}",
        f"\\newcommand{{\\FullLayouts}}{{{full['layouts_solved'][0]:.3f}}}",
        f"\\newcommand{{\\PeakOnMedian}}{{{full['peak_on']['median']:.2f}}}",
        f"\\newcommand{{\\PeakOffPninetyfive}}{{{full['peak_off']['p95']:.2f}}}",
        f"\\newcommand{{\\ThrLowCases}}{{{thr_low:.3f}}}",
        f"\\newcommand{{\\GridFortyEight}}{{{g48['cases'][0]:.3f}}}",
        f"\\newcommand{{\\GridSixtyFour}}{{{g64['cases'][0]:.3f}}}",
        f"\\newcommand{{\\GridNinetySix}}{{{g96_zs['cases'][0]:.3f}}}",
        f"\\newcommand{{\\GridNinetySixTrained}}{{{g96['cases'][0]:.3f}}}",
        f"\\newcommand{{\\GridOneTwentyEight}}{{{g128['cases'][0]:.3f}}}",
        f"\\newcommand{{\\RadTwentyFour}}{{{rad24['case11'][0]:.2f}}}",
        f"\\newcommand{{\\RadFour}}{{{load(f'eval_{TAG}_bradius4.json')['case11'][0]:.2f}}}",
        f"\\newcommand{{\\RadEight}}{{{load(f'eval_{TAG}_bradius8.json')['case11'][0]:.2f}}}",
        f"\\newcommand{{\\RadSixteen}}{{{load(f'eval_{TAG}_bradius16.json')['case11'][0]:.2f}}}",
    ]
    text = "\n".join(lines) + "\n"
    with open(os.path.join(BRIEF, "numbers.tex"), "w") as f:
        f.write(text)
    print("wrote numbers.tex")


def fig_limits():
    full = load(f"eval_{TAG}_fresh.json")
    per_tick = load(f"gen_{TAG}_long_pertick.json")
    radii = [4, 8, 16, 24]
    rad = [load(f"eval_{TAG}_bradius{r}.json") for r in radii]
    g48 = load(f"gen_{TAG}_grid48.json")
    g64 = load(f"gen_{TAG}_grid64.json")
    g96 = load(f"gen_{TAG}_grid96.json")
    g128 = load(f"gen_{TAG}_grid128.json")
    g96_zs = load("gen_0be9_grid96.json")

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
    ax.errorbar(
        xs, [c[0] for c in c11],
        yerr=[[c[0] - c[1] for c in c11], [c[2] - c[0] for c in c11]],
        fmt="none", ecolor="#333333", lw=0.8, capsize=2,
    )
    for x, c in zip(xs, c11):
        ax.text(x, min(1.08, c[2] + 0.03), f"{c[0]:.2f}", ha="center", fontsize=6.5)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("B may spread within (cells)")
    ax.set_ylabel("case 11 right")
    ax.set_title("(b) Limiting B's flood", loc="left")

    ax = axes[2]
    entries = [
        ("48", g48, False),
        ("64", g64, False),
        ("96 zs", g96_zs, False),
        ("96*", g96, True),
        ("128", g128, False),
    ]
    xs = range(len(entries))
    w = 0.38
    ax.bar([x - w / 2 for x in xs], [g["case10"][0] for _, g, _ in entries], width=w, color=C10, label="case 10")
    ax.bar([x + w / 2 for x in xs], [g["case11"][0] for _, g, _ in entries], width=w, color=C11, label="case 11")
    n = len(entries)
    for i, (_, _, trained) in enumerate(entries):
        if not trained:
            ax.patches[i].set_hatch("///")
            ax.patches[i + n].set_hatch("///")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([lab for lab, _, _ in entries])
    ax.set_ylim(0, 1.3)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel("grid side (* = trained at 96)")
    ax.set_ylabel("fraction right")
    ax.set_title("(c) Grid size transfer", loc="left")
    ax.legend(frameon=False, loc="upper center", ncol=2)

    fig.tight_layout(w_pad=1.2)
    out = os.path.join(HERE, "fig_limits.pdf")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def main():
    write_ablation_table()
    write_robust_table()
    write_numbers()
    fig_limits()


if __name__ == "__main__":
    main()
