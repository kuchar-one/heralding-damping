"""Lossy / dark-count detection with a squeezing bound for the 24 two-mode configurations of
Fiurasek, Quantum Sci. Technol. 11, 035074 (2026).
Map over efficiency eta (0.05 ... 1) and bound dB (1 ... 30, and unbounded)."""
import sys, os, json, itertools
import numpy as np

from heralding_damping.detection_common import analyze, run_jsonl
from heralding_damping.data_io import output_path
from heralding_damping import eq2_matrix
from heralding_damping.qst_configs import ROWS

etas = [round(0.05 * i, 2) for i in range(1, 20)] + [0.98, 0.99, 1.0]
dBs = [None] + list(range(1, 31))
deltas = [0.0]
mode = sys.argv[1] if len(sys.argv) > 1 else "loss"
if mode == "dark":
    etas = [0.5, 0.9, 1.0]
    deltas = [1e-3, 1e-2, 0.05, 0.2]
items = []
for ci, (n1, n2, nu, s1, s2, X1, X2, pS) in enumerate(ROWS):
    B = eq2_matrix([s1, s2], {(0, 1): nu})
    for eta, delta, dB in itertools.product(etas, deltas, dBs):
        key = f"{ci}|{eta}|{delta}|{dB}"
        items.append((key, (B, (n1, n2), eta, delta, dB)))
out = output_path(f"data/detection_qst_{mode}.jsonl")
def fn(B, n, eta, delta, dB):
    rec = analyze(B, n, eta, delta, dB)
    return rec
run_jsonl(out, items, fn)
print("done")
