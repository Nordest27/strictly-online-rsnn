#!/bin/bash
# Copy the tuned 30M Snake runs (fair Sobol search, Section sec:results-depth) from the ml_genn outputs into runs/.
SRC=${1:-/mnt/c/Users/norde/Projects/ml_genn/examples/eprop/outputs}
DST=$(dirname "$0")/runs
for f in "$SRC"/{hop_none_align,hop_4top_align,hop_4topm_align,t31_eprop_none,t31_eprop_4top,t31_eprop_4topm,f4_vsrc,f4_frzbot,f4_scram,f4_eprop,lad4_*,lad6_*,lad8_*}_s[0-9]"(0).csv"; do
  [ -f "$f" ] || continue
  b=$(basename "$f"); cp "$f" "$DST/${b%(0).csv}.csv"
done
