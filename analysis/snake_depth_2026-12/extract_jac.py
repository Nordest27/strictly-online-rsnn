"""Extract the per-population credit diagnostics from run logs (RL_JAC_DEBUG lines) into jac/<run>.csv:
episode, population, sum C^2 per neuron, sum Back^2 per neuron (both summed over the 10 games since the previous
line), cos(C, Back). Keeps every `every`-th logged episode. Usage: python extract_jac.py log [log ...]"""
import csv
import os
import re
import sys

PAT = re.compile(r"^\[jac\] ep (\d+) (\S+): sum C\^2 (\S+)\s+sum Back\^2 (\S+) \(per neuron\)\s+cos\(C, Back\) (\S+)")
HERE = os.path.dirname(os.path.abspath(__file__))


def main(paths, every=100):
    for p in paths:
        name = os.path.basename(p)[:-4]
        rows = []
        for line in open(p, errors="replace"):
            m = PAT.match(line)
            if m and int(m.group(1)) % every == 0:
                rows.append([int(m.group(1)), m.group(2)] + [float(x) for x in m.group(3, 4, 5)])
        if rows:
            with open(os.path.join(HERE, "jac", name + ".csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["episode", "population", "sumC2", "sumBack2", "cos"])
                w.writerows(rows)
            print(name, len(rows))


if __name__ == "__main__":
    main(sys.argv[1:])
