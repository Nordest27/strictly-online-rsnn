"""Learning curves for composing objectives (Section sec:results-compose): top hidden layer and motor pools frozen;
the value field's error is published as a second credit source (vsrc) or not (vsoma: same value field, soma noise
only, the matched control). Each run to its end (8L runs went past 20k games). Mean over seeds of the 500-game running mean of apples per game; band = min..max.
Usage: python fig_compose_curves.py [out.pdf]
"""
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
WIN = 500
PANELS = [("4 hidden layers", "d4top"), ("6 hidden layers", "d6a_top1"), ("8 hidden layers", "d8a_top1")]
SEEDS = ["", "_s1", "_s2"]
# reference palette: slot 1 blue, slot 2 orange
GROUPS = [("task + value error", "#257de0", "vsrc"), ("task only", "#f47230", "vsoma")]


def curve(name):
    s = np.array([float(r["score"]) for r in csv.DictReader(open(os.path.join(HERE, "runs", name + ".csv")))])
    c = np.convolve(s + 1.0, np.ones(WIN) / WIN, mode="valid")
    return np.arange(WIN, WIN + len(c)), c


def main(out):
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#555555", "xtick.color": "#555555", "ytick.color": "#555555"})
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2))
    for ax, (title, prefix) in zip(axes, PANELS):
        for label, colour, tag in GROUPS:
            names = [prefix + "_" + tag + s for s in SEEDS
                     if os.path.exists(os.path.join(HERE, "runs", prefix + "_" + tag + s + ".csv"))]
            cs = [curve(n) for n in names]
            n = min(len(c[1]) for c in cs)
            x = cs[0][0][:n] / 1000
            y = np.stack([c[1][:n] for c in cs])
            ax.fill_between(x, y.min(0), y.max(0), color=colour, alpha=0.15, lw=0)
            ax.plot(x, y.mean(0), color=colour, lw=1.5, label=f"{label}" if ax is axes[0] else None)
        ax.set_title(f"{title} ({len(names)} seeds)", fontsize=8)
        ax.set_xlabel("games (thousands)")
        ax.set_xticks(range(0, 30, 5))
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("apples per game")
    fig.legend(loc="upper center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "images", "compose_curves.pdf"))
