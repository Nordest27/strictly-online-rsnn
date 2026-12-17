Per-layer action decoding (ml_genn examples/eprop/rl/tools/action_depth.py): softmax decoder on PCA-100 spike counts per move,
70/30 time split, balanced accuracy (0.25 chance, 1 perfect). first = first 5000 moves (untrained), last = last 5000 moves
of 30M steps. 4L, top hidden layer + motor pools frozen. One seed per rule. Input = previous input frame.
