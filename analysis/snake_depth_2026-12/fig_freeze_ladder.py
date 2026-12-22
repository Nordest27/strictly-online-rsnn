"""Freeze ladder: Snake (motor pools frozen), apples per game at the end of training against the number of
layers frozen from the top (none; motor pools; pools + k hidden layers; all), for 4, 6 and 8 hidden layers.

Data: runs/<name>.csv (episode, score, ep_steps; apples = score + 1), copied by sync_tuned.sh. Every run trains for
30e6 simulation steps (ep_steps excludes the drain steps between games, so a finished run ends at ~25-29e6 summed
ep_steps); final = mean of the run's last 100 games. Runs still going are drawn hollow at their last 100 games.
Usage: python fig_freeze_ladder.py [out.pdf]
"""
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DONE_STEPS = 24e6
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a8a"   # reference palette slots 1, 2; grey = reference marks

# (depth, frozen hidden layers counted from the top) -> runs. Tuned hyperparameters (fair Sobol search), 30M steps,
# motor pools frozen. Synthetic e-prop with the value-error source (the 4L top-frozen task-only runs hop_4top_align
# are in Table tab:depth, not here); e-prop without its critic term. Every seed listed.
S = lambda pre: [f"{pre}_s{i}" for i in range(3)]
OURS = {(4, k): S(f"lad4_ours_top{k}") for k in range(4)}
# k = -1: nothing frozen, motor pools learn too (each rule's own tuned point for that setting; task-only)
OURS[(4, -1)] = S("hop_none_align")
OURS.update({(6, 1): S("f4_vsrc"), (8, 1): S("lad8_ours_top1")})
OURS.update({(6, k): S(f"lad6_ours_top{k}") for k in (2, 3, 4)})
EPROP = {(4, k): S(f"lad4_eprop_top{k}") for k in (0, 2, 3)}
EPROP[(4, -1)] = S("t31_eprop_none")
EPROP.update({(4, 1): S("t31_eprop_4top"), (6, 1): S("f4_eprop"), (8, 1): S("lad8_eprop_top1")})
EPROP.update({(6, k): S(f"lad6_eprop_top{k}") for k in (2, 3, 4)})
FLOOR = {4: ["d4all_frozen"], 8: ["d8a_frozen"]}     # every hidden layer frozen


def final(name):
    """(apples over the last 100 games, finished?)"""
    path = os.path.join(HERE, "runs", name + ".csv")
    if not os.path.exists(path):
        for r in csv.DictReader(open(os.path.join(HERE, "runs", "finals_from_logs.csv"))):
            if r["name"] == name:
                return float(r["apples_last100"]), False
        return None, False
    rows = list(csv.DictReader(open(path)))
    if len(rows) < 100:
        return None, False
    score = np.array([float(r["score"]) for r in rows]) + 1.0
    steps = sum(float(r["ep_steps"]) for r in rows)
    done = steps >= DONE_STEPS
    return float(score[-100:].mean()), done


def main(out):
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#555555", "axes.labelcolor": "#222222", "xtick.color": "#555555",
                         "ytick.color": "#555555"})
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.2), sharey=True)
    for ax, depth in zip(axes, (4, 6, 8)):
        for table, colour, marker, dx in ((OURS, BLUE, "o", -0.08), (EPROP, ORANGE, "s", 0.08)):
            xs, ms = [], []
            for (d, k), names in sorted(table.items()):
                if d != depth:
                    continue
                vals = []
                for nm in names:
                    v, done = final(nm)
                    if v is None:
                        continue
                    vals.append(v)
                    ax.plot(k + 1 + dx, v, marker, ms=4, mec=colour, mfc=colour if done else "white", mew=1.0, zorder=3)
                if vals:
                    xs.append(k + 1 + dx)
                    ms.append(np.mean(vals))
            if len(xs) > 1:
                ax.plot(xs, ms, "-", color=colour, lw=1.5, zorder=2)
        for nm in FLOOR.get(depth, []):
            v, _ = final(nm)
            if v is not None:
                ax.plot(depth + 1, v, "x", color=GREY, ms=5, mew=1.2, zorder=3)
        ax.set_title(f"{depth} hidden layers", fontsize=8)
        ax.set_xticks(range(depth + 2))
        ax.set_xticklabels(["none", "pools"] + [f"+{i}" for i in range(1, depth)] + ["all"], fontsize=6.5, rotation=45)
        ax.set_xlim(-0.5, depth + 1.5)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("apples per game")
    fig.supxlabel("frozen from the top: nothing, the motor pools, the pools and k hidden layers, everything", fontsize=8, y=0.02)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=BLUE, marker="o", ms=4, lw=1.5, label="synthetic e-prop"),
               Line2D([], [], color=ORANGE, marker="s", ms=4, lw=1.5, label="e-prop (random feedback)"),
               Line2D([], [], color=GREY, marker="x", ls="", ms=5, label="everything frozen"),
               Line2D([], [], color=GREY, marker="o", mfc="white", ls="", ms=4, label="still training")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "images", "freeze_ladder.pdf"))
