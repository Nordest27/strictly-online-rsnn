"""Credit through depth on the device (8 hidden layers, Snake, motor pools frozen; from the RL_JAC_DEBUG lines,
extracted by extract_jac.py). Excitatory populations only (Pop 2l-1 = layer l E).
 (a) sum of Back^2 per neuron (over 10 games) per layer, averaged over the last 3000 games of training
 (b) the same at layers 1, 4 and 7 over training (synthetic e-prop, eps 1e-30, mean over seeds; all-frozen dashed)
 (c) cos(C, Back) per layer over the last 3000 games: how well the learned links predict the first hop
Usage: python fig_credit_depth.py [out.pdf]
"""
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DEPTH = 8
# reference palette slots 1-3 (blue, orange, aqua); grey for the untrained reference
GROUPS = [("top frozen, $\\epsilon=10^{-30}$", "#257de0", ["d8a_top1_eps", "d8a_top1_eps_s1", "d8a_top1_eps_s2"]),
          ("top frozen, default $\\epsilon$", "#f47230", ["d8a_top1_vsrc", "d8a_top1_vsrc_s1"]),
          ("all hidden frozen", "#8a8a8a", ["d8a_frozen"])]


def load(run):
    out = {}
    for r in csv.DictReader(open(os.path.join(HERE, "jac", run + ".csv"))):
        out.setdefault(r["population"], []).append((int(r["episode"]), float(r["sumBack2"]), float(r["cos"])))
    return {k: np.array(v) for k, v in out.items()}


def late(d, col, last=3000):
    out = []
    for l in range(1, DEPTH + 1):
        a = d[f"Pop{2 * l - 1}"]
        out.append(a[a[:, 0] > a[:, 0].max() - last, col].mean())
    return np.array(out)


def main(out):
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#555555", "xtick.color": "#555555", "ytick.color": "#555555"})
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.2))
    layers = np.arange(1, DEPTH + 1)
    for label, colour, runs in GROUPS:
        ds = [load(r) for r in runs]
        b2 = np.stack([late(d, 1) for d in ds])
        cs = np.stack([late(d, 2) for d in ds])
        ls = "--" if colour == "#8a8a8a" else "-"
        axes[0].plot(layers, np.exp(np.log(b2).mean(0)), ls, color=colour, lw=1.5, marker="o", ms=3, label=label)
        axes[2].plot(layers, cs.mean(0), ls, color=colour, lw=1.5, marker="o", ms=3)
    for l, alpha in ((1, 1.0), (4, 0.65), (7, 0.35)):
        for runs, ls, colour in ((GROUPS[0][2], "-", "#257de0"), (GROUPS[2][2], "--", "#8a8a8a")):
            ds = [load(r)[f"Pop{2 * l - 1}"] for r in runs]
            n = min(len(d) for d in ds)
            x = ds[0][:n, 0] / 1000
            y = np.exp(np.mean([np.log(d[:n, 1] + 1e-30) for d in ds], 0))
            axes[1].plot(x, y, ls, color=colour, lw=1.2, alpha=alpha)
            if ls == "-":
                axes[1].text(x[-1] + 0.4, y[-1], f"L{l}", fontsize=7, va="center", color="#222222")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("hidden layer (1 = bottom)")
    axes[0].set_ylabel("sum Back$^2$ per neuron / 10 games")
    axes[0].set_title("(a) credit size, end of training", fontsize=8)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("games (thousands)")
    axes[1].set_title("(b) over training (dashed: all frozen)", fontsize=8)
    axes[1].set_xlim(0, 23)
    axes[2].set_ylim(0, 1)
    axes[2].set_xlabel("hidden layer (1 = bottom)")
    axes[2].set_ylabel("cos(C, Back)")
    axes[2].set_title("(c) learned links vs first hop", fontsize=8)
    for ax in (axes[0], axes[2]):
        ax.set_xticks(layers)
    for ax in axes:
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "images", "credit_depth.pdf"))
