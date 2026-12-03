"""Root counts of the extremal equations with PHCpack, reproducible (phc -b -0, fixed seed) and with an endpoint
classification that merges nearby endpoints on the corank-two locus of J = I - B K B^dag K.
Mode 'random': random complex configurations (same distribution and seed as bench_homotopy.py), m = 2..m_max,
 instances per m; each instance also run `repeats` times with random seeds (phc -b) to show the run-to-run spread;
 if the counts do not add up to the mixed volume, the instance is rerun in double-double precision (phc -b2 -0).
Mode 'sec5': the three-mode configuration of Sec. 5 of Fiurasek, Quantum Sci. Technol. 11, 035074 (2026)
 (s_j = i, nu = (6/7, -5/11, 2/3)) with patterns
 (1,1,1), (2,2,2), (1,2,3), (5,5,5)."""
import sys, os, re, json, math, shutil, subprocess, tempfile, time
import numpy as np
from heralding_damping.data_io import output_path
from bench_homotopy import F_coefficients, W_matrix, refine_root, phc_system, parse_phc
from heralding_damping import eq2_matrix, maximize, damped_matrix, sigma_max

def classify(B, C, n, endpoints, m):
    finite = [X for X in endpoints if np.all(np.isfinite(X))]
    locus, rest = [], []
    for X in finite:
        sv = np.linalg.svd(W_matrix(B, X), compute_uv=False)
        # corank-two points of J: second-smallest singular value at the rounding level (a looser threshold misclassifies
        # isolated roots with large |X_j|, where J is badly scaled); endpoints that are neither refine nor lie on the locus
        # are counted as unresolved
        (locus if sv[-2] < 1e-8 * sv[0] else rest).append(X)
    def merge(pts, tol):
        out = []
        for X in pts:
            if not any(np.max(np.abs(X - R)) < tol * max(1.0, np.max(np.abs(X))) for R in out):
                out.append(X)
        return out
    locus_d = merge(locus, 1e-3)
    roots, unresolved = [], []
    for X in rest:
        Y, ok = refine_root(C, n, X, maxit=60)
        if ok:
            if not any(np.max(np.abs(Y - R)) < 1e-8 * max(1.0, np.max(np.abs(Y))) for R in roots):
                roots.append(Y)
        else:
            unresolved.append(X)
    unresolved_d = merge(unresolved, 1e-3)
    # an unresolved endpoint close to a corank-two point is counted there
    unresolved_d = [X for X in unresolved_d if not any(np.max(np.abs(X - R)) < 1e-2 * max(1.0, np.max(np.abs(X))) for R in locus_d)]
    near_locus = [X for X in unresolved_d if np.linalg.svd(W_matrix(B, X), compute_uv=False)[-2] < 1e-4 * np.linalg.svd(W_matrix(B, X), compute_uv=False)[0]]
    phys = []
    for Y in roots:
        if np.max(np.abs(Y.imag)) <= 1e-9 * max(1.0, np.max(np.abs(Y))) and np.all(Y.real > 0):
            if sigma_max(damped_matrix(B, np.log(Y.real))[0]) < 1.0:
                phys.append(Y.real)
    return dict(endpoints=len(endpoints), isolated_roots=len(roots), corank2_points=len(locus_d), unresolved=len(unresolved_d),
                unresolved_near_locus=len(near_locus), physical=phys)

def run_phc(C, n, flags):
    work = tempfile.mkdtemp(prefix="phc9_")
    fin, fout = os.path.join(work, "sys.in"), os.path.join(work, "sys.out")
    open(fin, "w").write(phc_system(C, n))
    t0 = time.time()
    subprocess.run(["phc"] + flags + [fin, fout], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    wall = time.time() - t0
    text = open(fout).read()
    shutil.rmtree(work)
    return text, wall

def analyse(B, n, flags):
    C = F_coefficients(B)
    m = len(n)
    text, wall = run_phc(C, n, flags)
    res = parse_phc(text, m)
    sols = res.pop("solutions")
    cl = classify(B, C, n, sols, m)
    th, val, info = maximize(B, np.asarray(n, float))
    Xn = np.exp(th)
    dist = [float(np.max(np.abs(p - Xn) / Xn)) for p in cl.pop("physical")]
    return dict(flags=" ".join(flags), wall_seconds=wall, mixed_volume=res.get("mixed_volume"), total_degree=res.get("total_degree"),
                phc_failures=res.get("phc_failures"), physical_root_rel_distance_to_newton=dist, **cl)

mode = sys.argv[1]
out = output_path(f"extras/polynomial_route/homotopy_{mode}.jsonl")
fh = open(out, "w")
if mode == "random":
    m_max = int(sys.argv[2]); per_m = int(sys.argv[3]); repeats = int(sys.argv[4])
    rng = np.random.default_rng(20260916 + 4)          # the seed of bench_homotopy.py for m_max = 4
    for m in range(2, m_max + 1):
        for k in range(per_m if m <= 4 else 1):
            s = (rng.normal(size=m) + 1j * rng.normal(size=m)) / np.sqrt(2)
            nu = (rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))) / np.sqrt(2)
            n = rng.integers(1, 10, size=m)
            B = eq2_matrix(s, nu)
            runs = [analyse(B, n, ["-b", "-0"])]
            mv = runs[0]["mixed_volume"]
            if mv is not None and runs[0]["isolated_roots"] + runs[0]["corank2_points"] != mv and m <= 4:
                runs.append(analyse(B, n, ["-b2", "-0"]))
            if m <= 4:
                for r in range(repeats):
                    runs.append(analyse(B, n, ["-b"]))
            rec = dict(m=m, instance=k, n=n.tolist(), runs=runs)
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            print(m, k, n.tolist(), [(r["flags"], r["isolated_roots"], r["corank2_points"], r["unresolved"], round(r["wall_seconds"], 1)) for r in runs], flush=True)
else:
    B = eq2_matrix([1j, 1j, 1j], {(0, 1): 6/7, (0, 2): -5/11, (1, 2): 2/3})
    for n in ((1, 1, 1), (2, 2, 2), (1, 2, 3), (5, 5, 5)):
        runs = [analyse(B, np.array(n), ["-b", "-0"]), analyse(B, np.array(n), ["-b2", "-0"])]
        rec = dict(n=list(n), runs=runs)
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        print(n, [(r["flags"], r["mixed_volume"], r["isolated_roots"], r["corank2_points"], r["unresolved"], r["phc_failures"], round(r["wall_seconds"], 1)) for r in runs], flush=True)
fh.close()
print("done")
