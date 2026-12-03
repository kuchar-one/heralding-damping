"""Accuracy of the evaluator (points at 5, 15, 25, 35, 45 dB of the most squeezed normal mode): lossy_nb.lnp (loss and dark counts, m = 2, 3) against a 60-digit reference (mpmath series of
(1+Q)^(-1/2)) at identical double-precision points."""
import sys, os, json, time
import numpy as np

from detection_validate import lnp_mp
from heralding_damping import lossy_nb as L
from heralding_damping import eq2_matrix
from heralding_damping.data_io import output_path
rng = np.random.default_rng(20260917)
rows = []; worst = 0.0; t0 = time.time()
for trial in range(60):
    m = 2 if trial < 44 else 3
    if trial % 4 == 0 and m == 2:      # symmetric real sources of the eta_c table
        s, nu = [(-0.8, 3.0), (-0.8, 16.0), (-0.5, 32.0), (-0.3, 32.0)][trial // 4 % 4]
        B = eq2_matrix([s, s], {(0, 1): nu}).real.astype(complex); nn = int(rng.choice([4, 8, 16, 24])); n = (nn, nn)
    else:
        s = (rng.normal(size=m) + 1j * rng.normal(size=m)) / np.sqrt(2)
        nu = (rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))) / np.sqrt(2)
        B = eq2_matrix(s, nu); n = tuple(int(v) for v in rng.integers(1, 9 if m == 2 else 5, size=m))
    eta = float(rng.choice([0.05, 0.3, 0.7, 0.98])); delta = float(rng.choice([0.0, 0.0, 1e-3, 0.05, 0.2]))
    g = rng.normal(size=m)
    for label in (5, 15, 25, 35, 45):
        target = np.tanh(np.log(10) * label / 20)          # sigma_max at `label` dB
        lo, hi = -80.0, 20.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if L.smax(B, mid + g) < target: lo = mid
            else: hi = mid
        th = lo + g
        a = float(L.lnp(B, th, n, eta, delta)); b = lnp_mp(B, list(th), n, eta, delta)
        err = abs(a - b); worst = max(worst, err)
        rows.append(dict(m=m, n=list(n), eta=eta, delta=delta, point=label, theta=th.tolist(), lnp=a, lnp_mp=b, abs_err=err,
                         smax=float(L.smax(B, th))))
    print(trial, m, n, eta, delta, "worst so far", worst, round(time.time() - t0, 1), flush=True)
summary = dict(cases=len(rows), max_abs_err=worst, max_abs_err_by_dB={p: max(r["abs_err"] for r in rows if r["point"] == p)
               for p in (5, 15, 25, 35, 45)})
print(summary)
json.dump(dict(summary=summary, rows=rows), open(output_path("data/detection_accuracy.json"), "w"), indent=1)
