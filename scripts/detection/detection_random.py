"""Random two-mode generators under loss or dark counts, every squeezing bound 1..30 dB and unbounded: all local maxima,
per-instance output.  With probability 1/2 the control parameters s_j and nu_12 are real Gaussian (standard deviations
of s and nu drawn independently from {0.3, 1, 2}), otherwise complex Gaussian with one common scale drawn in the same
way; patterns n_j in {1, ..., 5}."""
import sys, os, itertools
import numpy as np
from heralding_damping.detection_common import analyze, run_jsonl
from heralding_damping.data_io import output_path
from heralding_damping import eq2_matrix
mode = sys.argv[1]; N = int(sys.argv[2]); seed = int(sys.argv[3])
rng = np.random.default_rng(seed)
dBs = [None] + list(range(1, 31))
items = []
for inst in range(N):
    kind = "real" if rng.random() < 0.5 else "complex"
    if kind == "real":
        s = rng.normal(size=2) * rng.choice([0.3, 1.0, 2.0]); nu = rng.normal(size=(2, 2)) * rng.choice([0.3, 1.0, 2.0])
    else:
        sc = rng.choice([0.3, 1.0, 2.0])
        s = sc * (rng.normal(size=2) + 1j * rng.normal(size=2)) / np.sqrt(2); nu = sc * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) / np.sqrt(2)
    B = eq2_matrix(s, nu)
    n = tuple(int(v) for v in rng.integers(1, 6, size=2))
    if mode == "loss":
        settings = [(e, 0.0) for e in (0.1, 0.3, 0.5, 0.7, 0.9)]
    else:
        settings = [(1.0, d) for d in (1e-3, 1e-2, 0.05, 0.2)]
    for (eta, delta), dB in itertools.product(settings, dBs):
        items.append((f"{inst}|{eta}|{delta}|{dB}", (B, n, eta, delta, dB, kind, inst)))
out = output_path(f"data/detection_random_{mode}_m2_s{seed}.jsonl")
def fn(B, n, eta, delta, dB, kind, inst):
    rec = analyze(B, n, eta, delta, dB)
    rec["inst"] = inst; rec["kind"] = kind
    rec["B"] = [[[float(z.real), float(z.imag)] for z in row] for row in np.asarray(B)]
    return rec
run_jsonl(out, items, fn)
print("done")
