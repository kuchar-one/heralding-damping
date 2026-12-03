"""CPU time of one complete optimization, maximize(B, n) with its default starting point (bisection on the diagonal to
sigma_max = 1/2 with tolerance 1e-4), single thread; the time of the starting point alone is reported separately.
Instances as in bench_newton.py (seed 20260918 + m).  Run with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 on an idle
machine."""
import os, sys, json, time
import numpy as np
from heralding_damping import maximize, diagonal_start, gradient, hessian
from heralding_damping.data_io import output_path    # bench_newton.py imports it below the part run here
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_newton.py")).read().split("def start(")[0])      # instances()
rows = []
for m, N in ((1, 200), (2, 200), (3, 200), (5, 200), (8, 200), (12, 200), (20, 200), (30, 200), (50, 200), (100, 100)):
    insts = instances(m, N)
    t_total, t_start = [], []
    for B, n in insts:
        maximize(B, n.astype(float))                                   # warm-up
        reps = 5
        c0 = time.process_time()
        for _ in range(reps):
            maximize(B, n.astype(float))
        t_total.append((time.process_time() - c0) / reps)
        c0 = time.process_time()
        for _ in range(reps):
            diagonal_start(B)
        t_start.append((time.process_time() - c0) / reps)
    B, n = insts[0]; th0 = diagonal_start(B); reps = 200; c0 = time.process_time()
    for _ in range(reps):
        gradient(B, n.astype(float), th0); hessian(B, n.astype(float), th0)
    ev = (time.process_time() - c0) / reps
    row = dict(m=m, N=N, total_median_ms=1e3 * float(np.median(t_total)), total_p95_ms=1e3 * float(np.percentile(t_total, 95)),
               total_max_ms=1e3 * float(np.max(t_total)), start_median_ms=1e3 * float(np.median(t_start)),
               grad_hess_ms=1e3 * ev)
    rows.append(row); print(row, flush=True)
json.dump(rows, open(output_path("data/bench_newton_timing.json"), "w"), indent=1)
