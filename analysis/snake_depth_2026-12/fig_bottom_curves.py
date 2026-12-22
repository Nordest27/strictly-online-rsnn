"""Learning curves for the six-layer bottom test (Table tab:bottom): L1-L2 learn with synthetic e-prop, are frozen,
or receive scrambled credit (same size, fixed random sign per neuron). 6L, motor pools and top hidden layer frozen,
value-error source, tuned hyperparameters, 30M steps (runs copied by sync_tuned.sh). Mean over seeds of the 500-game
running mean of apples per game against simulation steps; band = min..max over seeds.
Usage: python fig_bottom_curves.py [out.pdf]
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
GRID = np.linspace(1.0, 25.0, 400)   # millions of summed ep_steps (drain steps between games excluded)
# reference palette: slot 1 blue, slot 2 orange, slot 3 aqua
GROUPS = [("L1-L2 learn (synthetic e-prop)", "#257de0", ["f4_vsrc_s0", "f4_vsrc_s1", "f4_vsrc_s2"]),
          ("L1-L2 frozen", "#f47230", ["f4_frzbot_s0", "f4_frzbot_s1", "f4_frzbot_s2"]),
          ("L1-L2 scrambled credit", "#00b894", ["f4_scram_s0", "f4_scram_s1", "f4_scram_s2"])]


def curve(name):
    rows = list(csv.DictReader(open(os.path.join(HERE, "runs", name + ".csv"))))
    s = np.array([float(r["score"]) for r in rows]) + 1.0
    t = np.cumsum([float(r["ep_steps"]) for r in rows]) / 1e6
    c = np.convolve(s, np.ones(WIN) / WIN, mode="valid")
    return np.interp(GRID, t[WIN - 1:], c)


def main(out):
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#555555", "xtick.color": "#555555", "ytick.color": "#555555"})
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    for label, colour, names in GROUPS:
        y = np.stack([curve(n) for n in names])
        x = GRID
        ax.fill_between(x, y.min(0), y.max(0), color=colour, alpha=0.15, lw=0)
        ax.plot(x, y.mean(0), color=colour, lw=1.5)
        ax.text(x[-1] + 0.4, y.mean(0)[-1], label.split(" (")[0].replace("L1-L2 ", ""), color="#222222",
                fontsize=7, va="center")
    ax.set_xlabel("simulation steps (millions)")
    ax.set_ylabel("apples per game (500-game mean)")
    ax.set_xlim(0, GRID[-1] + 5.5)
    ax.set_xticks(range(0, 26, 5))
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("6 layers, top frozen: what L1-L2 receive", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "images", "bottom_curves.pdf"))
