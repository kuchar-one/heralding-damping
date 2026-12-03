"""Permutation-symmetric two-mode generators s1 = s2 = s (real), nu12 = nu, pattern (n, n): all local maxima under
loss for every efficiency of the grid and every squeezing bound (1 dB steps) (the broad scan of the table of search
results, with a full search for local maxima at every point)."""
import sys, os, itertools
from heralding_damping.detection_common import analyze, run_jsonl
from heralding_damping.data_io import output_path
from heralding_damping import eq2_matrix
etas = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98]
svals = [-3.0, -2.0, -1.2, -0.8, -0.5, -0.3, -0.2, 0.0, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 3.0]
nuvals = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 16.0, 32.0]
dBs = [None] + list(range(1, 31))
part = int(sys.argv[1]) if len(sys.argv) > 1 else 0
nparts = int(sys.argv[2]) if len(sys.argv) > 2 else 1
items = []
for idx, (s, nu, nn) in enumerate(itertools.product(svals, nuvals, [1, 2, 4, 8])):
    if idx % nparts != part:
        continue
    B = eq2_matrix([s, s], {(0, 1): nu}).real
    for eta, dB in itertools.product(etas, dBs):
        items.append((f"{s}|{nu}|{nn}|{eta}|{dB}", (B, (nn, nn), eta, 0.0, dB, True)))
out = output_path(f"data/detection_symmetric_p{part}of{nparts}.jsonl")
run_jsonl(out, items, lambda B, n, eta, delta, dB, sym: analyze(B, n, eta, delta, dB, symmetric=sym))
print("done")
