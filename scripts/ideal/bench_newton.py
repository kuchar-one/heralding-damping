"""Newton benchmark (theta = ln X, A = Lambda B Lambda; B of the form of
Fiurasek, Quantum Sci. Technol. 11, 035074 (2026), with complex normal
s_j, nu_jk of variance 1, i.e. (N(0,1) + i N(0,1))/sqrt 2; n_j uniform on {1..9}).
One set of instances per m (seed 20260918 + m) is used for Table S1, the large-pattern test (first 50 instances,
n_j -> c n_j) and the start-point comparison (m = 8, first 50 instances) of Suppl. Sec. S2 (Newton's method).
Counts: 'newton' = Newton steps until lambda^2/2 < 1e-12; 'polish' = extra full steps (at most 3)."""
import sys, json, time
import numpy as np
from heralding_damping import eq2_matrix, damped_matrix, sigma_max, admissible, newton, maximize, diagonal_start

def instances(m, N):
    rng = np.random.default_rng(20260918 + m)
    out = []
    for _ in range(N):
        s = (rng.normal(size=m) + 1j * rng.normal(size=m)) / np.sqrt(2)
        nu = (rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))) / np.sqrt(2)
        out.append((eq2_matrix(s, nu), rng.integers(1, 10, size=m)))
    return out

def start(B, kind, rng):
    """'diagonal' is the default start of heralding_damping.newton/maximize (bisection to 1e-4 on the diagonal,
    sigma_max = 1/2); the other starts are used only for the start-point comparison."""
    m = B.shape[0] - 1
    if kind == "diagonal":
        return diagonal_start(B)
    target, g = dict(diagonal=(0.5, np.zeros(m)), deep=(1e-3, np.zeros(m)), edge=(0.99, np.zeros(m)))[kind] if kind != "random" \
        else (rng.uniform(0.05, 0.99), rng.normal(size=m))
    lo, hi = -200.0, 200.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if admissible(B, mid + g, cap=target): lo = mid
        else: hi = mid
    return lo + g

def dB(s): return 10 * np.log10((1 + s) / (1 - s))

mode = sys.argv[1] if len(sys.argv) > 1 else "all"
out = {}
if mode in ("all", "table1"):
    rows = []
    for m, N in ((1, 1000), (2, 1000), (3, 1000), (5, 1000), (8, 1000), (12, 1000), (20, 1000), (30, 500), (50, 300)):
        insts = instances(m, N); rng = np.random.default_rng(7 + m)
        its, pol, res, sq, times, slow = [], [], [], [], [], []
        spread = 0.0
        for i, (B, n) in enumerate(insts):
            t0 = time.perf_counter()
            th, info = newton(B, n.astype(float), theta0=start(B, "diagonal", rng), maxiter=1000)
            times.append(time.perf_counter() - t0)
            its.append(info["iterations"]); pol.append(info["polish"]); res.append(info["residual"])
            sq.append(dB(sigma_max(damped_matrix(B, th)[0])))
            if info["iterations"] > 20: slow.append(i)
            if i < 20:
                for _ in range(5):
                    th2, _ = newton(B, n.astype(float), theta0=start(B, "random", rng), maxiter=1000)
                    spread = max(spread, float(np.max(np.abs(th2 - th))))
        its = np.array(its); tot = its + np.array(pol)
        row = dict(m=m, N=N, median=float(np.median(its)), p95=float(np.percentile(its, 95)), p99=float(np.percentile(its, 99)),
                   max=int(its.max()), frac_gt20=float(np.mean(its > 20)),
                   total_median=float(np.median(tot)), total_max=int(tot.max()), polish_max=int(max(pol)),
                   max_residual=float(max(res)), median_time_ms=1e3 * float(np.median(times)),
                   squeezing_dB_median=float(np.median(sq)), squeezing_dB_p5=float(np.percentile(sq, 5)), squeezing_dB_p95=float(np.percentile(sq, 95)),
                   restart_spread=spread, slow_instances=slow)
        rows.append(row); print(row, flush=True)
    out["table1"] = rows
if mode in ("all", "scale"):
    rows = []
    for m in (3, 8, 20, 50):
        insts = instances(m, 50); rng = np.random.default_rng(99 + m)
        for s in (1, 10, 100, 1000, 10000):
            cell = dict(m=m, scale=s)
            for label, cont in (("plain", False), ("continuation", True)):
                its, conv = [], 0
                for B, n in insts:
                    th0 = start(B, "diagonal", rng)
                    if cont:
                        th, val, info = maximize(B, (n * s).astype(float), theta0=th0, maxiter=1000); it = info["iterations_total"]
                    else:
                        th, info = newton(B, (n * s).astype(float), theta0=th0, maxiter=1000); it = info["iterations"]
                    its.append(it); conv += int(info["converged"] and info["residual"] <= 1e-8 * max(1.0, float(np.max(n * s))))
                cell[label] = dict(median=float(np.median(its)), max=int(max(its)), converged=conv)
            rows.append(cell); print(cell, flush=True)
    out["scale"] = rows
if mode in ("all", "starts"):
    rows = []
    insts = instances(8, 50); rng = np.random.default_rng(123)
    for kind in ("diagonal", "deep", "edge", "random"):
        its = []
        for B, n in insts:
            th, val, info = maximize(B, n.astype(float), theta0=start(B, kind, rng), maxiter=1000)
            its.append(info["iterations_total"])
        rows.append(dict(start=kind, median=float(np.median(its)), max=int(max(its)))); print(rows[-1], flush=True)
    out["starts"] = rows
if mode == "first":
    # per-instance record of the first 20 instances of every m of Table S1 (diagonal start, as in Table S1); the smoke test
    # reruns it and compares, since bench_newton.json stores only the statistics of Table S1
    rows = []
    for m, N in ((1, 1000), (2, 1000), (3, 1000), (5, 1000), (8, 1000), (12, 1000), (20, 1000), (30, 500), (50, 300)):
        for i, (B, n) in enumerate(instances(m, 20)):
            th, info = newton(B, n.astype(float), theta0=start(B, "diagonal", None), maxiter=1000)
            rows.append(dict(m=m, instance=i, iterations=int(info["iterations"]), polish=int(info["polish"]),
                             residual_below_1e_12=bool(info["residual"] < 1e-12), squeezing_dB=round(float(dB(sigma_max(damped_matrix(B, th)[0]))), 6)))
    out["first"] = rows
    print(f"first 20 instances of Table S1 for each m: {len(rows)} runs, largest step count {max(r['iterations'] for r in rows)}")
from heralding_damping.data_io import output_path
json.dump(out, open(output_path("data/bench_newton.json" if mode == "all" else f"data/bench_newton_{mode}.json"), "w"), indent=1)
