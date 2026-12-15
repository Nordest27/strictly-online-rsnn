"""Freeze ladder: Snake (motor pools frozen), apples per game at the end of training against the number of
hidden layers frozen from the top, for 4, 6 and 8 hidden layers.

Data: runs/<name>.csv (episode, score, ep_steps; apples = score + 1). Training runs until both 20000 games and 8e6
simulation steps are done (ep_steps excludes the drain steps between games, so a finished run that went past 20000
games ends at ~6.7-7e6 summed ep_steps); final = mean of the run's last 100 games. Runs stopped earlier are drawn hollow
at their last 100 games.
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
GAMES = 20000
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a8a"   # reference palette slots 1, 2; grey = reference marks

# (depth, frozen hidden layers counted from the top) -> runs. Base rule only: policy source, default AdaBelief
# epsilon, relays K=4, no value source; every seed listed.
OURS = {
    (4, 0): ["d4ref_k1"],
    (4, 1): ["d4top_k1_r0", "d4top_k1_r1", "d4top_k1_r2"],
    (4, 2): ["d4f2_s0", "d4f2_s1", "d4f2_s2"],
    (4, 3): ["d4bot_k4", "d4bot_k4_s1", "d4bot_k4_s2"],
    (6, 0): ["d6a_full"],
    (6, 1): ["d6a_top1"],
    (6, 3): ["d6a_low3", "d6a_low3_s1"],
    (8, 0): ["d8a_full", "d8a_full_s1", "d8a_full_s2"],
    (8, 3): ["d8a_low5"],
    (8, 4): ["d8a_low4", "d8a_low4_s1", "d8a_low4_s2"],
}
EPROP = {(4, 0): ["d4f0_eprop_s0"], (4, 1): ["d4top_eprop", "d4top_eprop_s1"], (4, 2): ["d4f2_eprop_s0"], (4, 3): ["d4f3_eprop_s0"]}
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
    done = len(rows) >= GAMES and (len(rows) == GAMES or steps >= 0.8 * 8e6)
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
                    ax.plot(k + dx, v, marker, ms=4, mec=colour, mfc=colour if done else "white", mew=1.0, zorder=3)
                if vals:
                    xs.append(k + dx)
                    ms.append(np.mean(vals))
            if len(xs) > 1:
                ax.plot(xs, ms, "-", color=colour, lw=1.5, zorder=2)
        for nm in FLOOR.get(depth, []):
            v, _ = final(nm)
            if v is not None:
                ax.plot(depth, v, "x", color=GREY, ms=5, mew=1.2, zorder=3)
        ax.set_title(f"{depth} hidden layers", fontsize=8)
        ax.set_xticks(range(depth + 1))
        ax.set_xlim(-0.5, depth + 0.5)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("hidden layers frozen (from the top)")
    axes[0].set_ylabel("apples per game")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=BLUE, marker="o", ms=4, lw=1.5, label="synthetic e-prop"),
               Line2D([], [], color=ORANGE, marker="s", ms=4, lw=1.5, label="e-prop (random feedback)"),
               Line2D([], [], color=GREY, marker="x", ls="", ms=5, label="all hidden frozen"),
               Line2D([], [], color=GREY, marker="o", mfc="white", ls="", ms=4, label="stopped before 20k games")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "images", "freeze_ladder.pdf"))
