"""Residual max_j |n_j - <n_j>| at the stopping test lambda^2/2 < 1e-12 (no polishing), Table S1 instances."""
import os, sys, json
from heralding_damping.data_io import output_path    # bench_newton.py imports it below the part run here
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_newton.py")).read().split("mode = sys.argv")[0])
rows = []
for m, N in ((1, 1000), (2, 1000), (3, 1000), (5, 1000), (8, 1000), (12, 1000), (20, 1000), (30, 500), (50, 300)):
    insts = instances(m, N); rng = np.random.default_rng(0)
    res0, res3 = [], []
    for B, n in insts:
        th0 = start(B, "diagonal", rng)
        th, info = newton(B, n.astype(float), theta0=th0, maxiter=1000, polish_steps=0)
        res0.append(info["residual"])
        th, info = newton(B, n.astype(float), theta0=th0, maxiter=1000, polish_steps=3)
        res3.append(info["residual"])
    row = dict(m=m, N=N, stop_median=float(np.median(res0)), stop_max=float(np.max(res0)), polished_max=float(np.max(res3)))
    rows.append(row); print(row, flush=True)
json.dump(rows, open(output_path("data/bench_newton_residual.json"), "w"), indent=1)
