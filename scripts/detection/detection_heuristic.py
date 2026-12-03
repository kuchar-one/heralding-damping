"""Mean matching as a heuristic under imperfect detection (m = 2), with and without a squeezing bound.
For random complex instances, the damping from (a) the ideal-detection optimum (<n> = n, or its bounded version) and
(b) matching the registered means (eta <n> + d = n) is compared with the global maximum found by the grid search
(maxfind2, all local maxima).  Per-instance output."""
import sys, os, json, time
import numpy as np
from heralding_damping.data_io import output_path, limit_count

from heralding_damping.detection_common import analyze, mu_from_dB
from heralding_damping import eq2_matrix, maximize, maximize_capped, damped_matrix, sigma_max
from heralding_damping import lossy_nb as L
N = limit_count(int(sys.argv[1])); seed = int(sys.argv[2])
rng = np.random.default_rng(seed)
out = output_path(f"data/detection_heuristic_m2_s{seed}.jsonl")
with open(out, "w") as fh:
    for inst in range(N):
        s = (rng.normal(size=2) + 1j * rng.normal(size=2)) / np.sqrt(2)
        nu = (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) / np.sqrt(2)
        B = eq2_matrix(s, nu)
        n = rng.integers(1, 6, size=2)
        eta = float(rng.choice([0.5, 0.7, 0.8, 0.9, 0.95])); d = float(rng.choice([0.0, 0.0, 1e-3, 1e-2]))
        rec = dict(inst=inst, n=n.tolist(), eta=eta, d=d, rows=[])
        for dB in (None, 6, 10, 15, 20):
            mu = mu_from_dB(dB)
            a = analyze(B, tuple(n), eta, d, dB)
            best = a["maxima"][0]["lnp"] if a["maxima"] else None
            target = np.maximum((n - d) / eta, 1e-6)
            if dB is None:
                th_i = maximize(B, n.astype(float))[0]
                th_d = maximize(B, target)[0]
            else:
                th_i = maximize_capped(B, n.astype(float), mu)[0]
                th_d = maximize_capped(B, target, mu)[0]
            cap = mu * (1 + 1e-9) if dB is not None else 1.0
            fi = L.lnp(B, th_i, tuple(n), eta, d, cap=cap); fd = L.lnp(B, th_d, tuple(n), eta, d, cap=cap)
            rec["rows"].append(dict(dB=dB, n_max=a["n_max"], best=best, loss_ideal=(best - fi) if best is not None else None,
                                    loss_detected=(best - fd) if best is not None else None))
        fh.write(json.dumps(rec) + "\n"); fh.flush()
print("done")
