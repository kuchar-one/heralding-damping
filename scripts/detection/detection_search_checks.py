"""Checks of the search for local maxima (Supplemental Material, Sec. S4).

Mode 'ideal': 300 random two-mode sources (control parameters as in detection_random.py, patterns n_j in 1..5) with
ideal detection and a bound drawn from {none, 6, 10, 15, 20 dB}.  The search must find exactly one maximum.
Mode 'fine': 600 random combinations of source (as above), pattern, detector (efficiency from {0.1, 0.3, 0.5, 0.7,
0.9}, mean dark count from {0, 1e-3, 1e-2}) and bound (none or 1..30 dB).  The number of maxima found with the default
grid is compared with a grid four times finer in theta_1 - theta_2 (du = 0.025) with 160 depths down to 1e-8.
Output: detection_search_checks_{mode}.jsonl (one record per case); python scripts/detection/detection_search_checks.py ideal | fine."""
import sys, os
import numpy as np
from heralding_damping.detection_common import analyze, run_jsonl
from heralding_damping.data_io import output_path, read_jsonl
from collections import Counter
from heralding_damping import eq2_matrix

mode = sys.argv[1]
rng = np.random.default_rng({"ideal": 41, "fine": 42}[mode])

def source():
    kind = "real" if rng.random() < 0.5 else "complex"
    if kind == "real":
        s = rng.normal(size=2) * rng.choice([0.3, 1.0, 2.0]); nu = rng.normal(size=(2, 2)) * rng.choice([0.3, 1.0, 2.0])
    else:
        sc = rng.choice([0.3, 1.0, 2.0])
        s = sc * (rng.normal(size=2) + 1j * rng.normal(size=2)) / np.sqrt(2); nu = sc * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) / np.sqrt(2)
    n = tuple(int(v) for v in rng.integers(1, 6, size=2))
    return kind, eq2_matrix(s, nu), n

items = []
if mode == "ideal":
    for inst in range(300):
        kind, B, n = source()
        dB = [None, 6, 10, 15, 20][int(rng.integers(0, 5))]
        items.append((f"{inst}", (B, n, 1.0, 0.0, dB, kind)))
    def fn(B, n, eta, delta, dB, kind):
        a = analyze(B, n, eta, delta, dB)
        return dict(kind=kind, n=list(n), dB=dB, n_max=a["n_max"])
else:
    for inst in range(600):
        kind, B, n = source()
        eta = float(rng.choice([0.1, 0.3, 0.5, 0.7, 0.9])); delta = float(rng.choice([0.0, 1e-3, 1e-2]))
        dB = [None] + list(range(1, 31))
        dB = dB[int(rng.integers(0, 31))]
        items.append((f"{inst}", (B, n, eta, delta, dB, kind)))
    def fn(B, n, eta, delta, dB, kind):
        a = analyze(B, n, eta, delta, dB)
        b = analyze(B, n, eta, delta, dB, grid=dict(du=0.025, nd=160, dmin=1e-8))
        return dict(kind=kind, n=list(n), eta=eta, delta=delta, dB=dB, n_max=a["n_max"], n_max_fine=b["n_max"],
                    lnp=[m["lnp"] for m in a["maxima"]], lnp_fine=[m["lnp"] for m in b["maxima"]])

out = output_path(f"data/detection_search_checks_{mode}.jsonl")
run_jsonl(out, items, fn)
R = read_jsonl(out, fresh=True) if os.path.exists(out) else read_jsonl(out)
if mode == "ideal":
    print(f"ideal detection: {len(R)} cases, number of maxima found: {dict(sorted(Counter(r['n_max'] for r in R).items()))}")
else:
    same = sum(r["n_max"] == r["n_max_fine"] for r in R)
    dl = max((abs(a - b) for r in R if r["n_max"] == r["n_max_fine"] for a, b in zip(r["lnp"], r["lnp_fine"])), default=0.0)
    print(f"finer grid: {len(R)} cases, same number of maxima in {same}; numbers of maxima with the default grid: "
          f"{dict(sorted(Counter(r['n_max'] for r in R).items()))}; largest difference of ln p_S at the maxima {dl:.1e}")
