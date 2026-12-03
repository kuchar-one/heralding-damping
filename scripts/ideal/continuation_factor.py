"""Continuation factor of maximize() (Sec. III C, Suppl. Sec. S2): total Newton steps and time for the factors 2, 4, 8 and 16
on random directly coupled sources (bench_newton.instances) with the patterns scaled by 10^2, 10^3 and 10^4, from the
diagonal start. Output: continuation_factor.log."""
import sys, os, time, numpy as np
from heralding_damping import maximize
# the definitions of bench_newton.py (instances, start) without its benchmark, which importing it would run
BN = {}
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_newton.py")).read().split("mode = sys.argv")[0], BN)
for m in (2, 8):
    insts = BN["instances"](m, 20)
    for scale in (1e2, 1e3, 1e4):
        row = []
        for f in (2.0, 4.0, 8.0, 16.0):
            steps, t, ok = [], 0.0, 0
            rng = np.random.default_rng(5)
            for B, n in insts:
                th0 = BN["start"](B, "diagonal", rng)
                t0 = time.perf_counter()
                th, val, info = maximize(B, n.astype(float) * scale, theta0=th0, maxiter=1000, factor=f)
                t += time.perf_counter() - t0
                steps.append(info["iterations_total"]); ok += bool(info["converged"])
            row.append(f"factor {f:g}: median steps {np.median(steps):.0f}, max {max(steps)}, converged {ok}/{len(insts)}, time/instance {1e3*t/len(insts):.1f} ms")
        print(f"m={m} pattern x{scale:g}:\n   " + "\n   ".join(row), flush=True)
