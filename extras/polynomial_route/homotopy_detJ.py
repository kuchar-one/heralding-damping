"""det J at the isolated roots found by PHCpack (polynomial route; not in the arXiv version): for the random instances of
homotopy_reproducible.py (m = 2, 3, 4, fixed seed runs), every isolated root is refined and |det J| is compared with
the product of the row norms of J (Hadamard ratio, 1 for orthogonal rows, 0 for a singular J), and the smallest
singular value of J is compared with the largest.  A root counts as a root with det J = 0 if |det J| is below 1e-12 times the sum of
the moduli of the monomials of det J at the root (the scale of its rounding error); at the endpoints on the corank-two locus of J,
where det J = 0 exactly, this ratio is also recorded as a control.  The singular-value ratio is not scale invariant: J is badly
scaled at roots with large |X_j|.  Roots on the coordinate hyperplanes X_j = 0 are counted separately.  Output: homotopy_detJ.json."""
import sys, os, json, itertools
import numpy as np
from heralding_damping.data_io import write_json
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "homotopy_reproducible.py")).read().split("mode = sys.argv[1]")[0]
exec(src)                                           # run_phc, parse_phc, W_matrix, refine_root, F_coefficients, eq2_matrix

def svr_of(B, X):
    sv = np.linalg.svd(W_matrix(B, X), compute_uv=False)
    return float(sv[-1] / sv[0])

def rel_det(C, X):
    """|det J| / sum over monomials of |c_a X^a| for det J = sum_a c_a X^a."""
    m = C.ndim
    terms = np.array([C[idx] * np.prod([X[j] ** idx[j] for j in range(m)]) for idx in itertools.product(range(3), repeat=m)])
    return float(abs(terms.sum()) / np.abs(terms).sum())

def rel_det_mp(C, n, X, dps=50, iters=40):
    """Newton refinement of the root X of Q_j = (X_j d/dX_j + 2 n_j) det J in dps-digit arithmetic; returns the relative
    |det J| at the refined root and the relative shift of the root."""
    import mpmath as mp
    mp.mp.dps = dps
    m = C.ndim
    exps = [e for e in itertools.product(range(3), repeat=m) if C[e] != 0.0]
    coef = [mp.mpf(float(C[e])) for e in exps]
    Y = [mp.mpc(complex(x)) for x in X]
    for _ in range(iters):
        v = [mp.mpc(0)] * m; Jm = mp.matrix(m, m)
        for e, c in zip(exps, coef):
            mono = mp.fprod([Y[k] ** e[k] for k in range(m)])
            for j in range(m):
                v[j] += (2 * int(n[j]) + e[j]) * c * mono
                for k in range(m):
                    if e[k] > 0:
                        d = e[k] * mp.fprod([Y[l] ** (e[l] - (1 if l == k else 0)) for l in range(m)])
                        Jm[j, k] += (2 * int(n[j]) + e[j]) * c * d
        step = mp.lu_solve(Jm, -mp.matrix(v))
        Y = [Y[k] + step[k] for k in range(m)]
        if max(abs(s) for s in step) < mp.mpf(10) ** (-dps + 5) * max(1, max(abs(y) for y in Y)):
            break
    terms = [c * mp.fprod([Y[k] ** e[k] for k in range(m)]) for e, c in zip(exps, coef)]
    rel = abs(mp.fsum(terms)) / mp.fsum([abs(x) for x in terms])
    shift = max(abs(complex(Y[k]) - X[k]) for k in range(m)) / max(1.0, float(np.max(np.abs(X))))
    return float(rel), float(shift)

def hadamard_ratio(J):
    return float(abs(np.linalg.det(J)) / np.prod(np.linalg.norm(J, axis=1)))

rows = []
rng = np.random.default_rng(20260916 + 4)          # the seed of homotopy_reproducible.py, mode random
for m in (2, 3, 4):
    for k in range(3):
        s = (rng.normal(size=m) + 1j * rng.normal(size=m)) / np.sqrt(2)
        nu = (rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))) / np.sqrt(2)
        n = rng.integers(1, 10, size=m)
        B = eq2_matrix(s, nu)
        C = F_coefficients(B)
        text, wall = run_phc(C, n, ["-b", "-0"])
        res = parse_phc(text, m)
        roots, locus_rel = [], []
        for X in res["solutions"]:
            if not np.all(np.isfinite(X)):
                continue
            sv = np.linalg.svd(W_matrix(B, X), compute_uv=False)
            if sv[-2] < 1e-8 * sv[0]:
                locus_rel.append(rel_det(C, X))       # corank-two point of J: det J = 0
                continue
            Y, ok = refine_root(C, n, X, maxit=60)
            if ok and not any(np.max(np.abs(Y - R)) < 1e-8 * max(1.0, np.max(np.abs(Y))) for R in roots):
                roots.append(Y)
        ratios = [hadamard_ratio(W_matrix(B, Y)) for Y in roots]
        svr = [float(np.linalg.svd(W_matrix(B, Y), compute_uv=False)[-1] / np.linalg.svd(W_matrix(B, Y), compute_uv=False)[0]) for Y in roots]
        on_plane = sum(bool(np.min(np.abs(Y)) < 1e-10 * max(1.0, np.max(np.abs(Y)))) for Y in roots)
        rel = [rel_det(C, Y) for Y in roots]
        # 50-digit refinement of the roots with the three smallest values of either measure
        crit = sorted(set(sorted(range(len(roots)), key=lambda i: rel[i])[:3]) | set(sorted(range(len(roots)), key=lambda i: svr_of(B, roots[i]))[:3]))
        mp_check = []
        for i in crit:
            r50, shift = rel_det_mp(C, n, roots[i])
            mp_check.append(dict(rel_detJ=rel[i], rel_detJ_50digits=r50, relative_change=abs(r50 - rel[i]) / rel[i], root_shift=shift))
        small = sum(r < 1e-12 for r in rel)
        sv_thresholds = {f"{th:.0e}": int(sum(r < th for r in svr)) for th in (1e-8, 1e-7, 1e-6, 1e-5)}
        rows.append(dict(m=m, instance=k, n=n.tolist(), isolated_roots=len(roots), on_coordinate_hyperplanes=on_plane,
                         detJ_zero=small, rel_detJ_min=min(rel) if rel else None, locus_points=len(locus_rel), locus_rel_detJ_max=max(locus_rel) if locus_rel else None,
                         sv_ratio_below=sv_thresholds, mp_check=mp_check, sv_ratio_min=min(svr) if svr else None, sv_ratio_median=float(np.median(svr)) if svr else None,
                         hadamard_ratio_min=min(ratios) if ratios else None,
                         hadamard_ratio_median=float(np.median(ratios)) if ratios else None, wall_seconds=wall))
        print(rows[-1], flush=True)
write_json(rows, "extras/polynomial_route/homotopy_detJ.json", indent=1)
tot = sum(r["isolated_roots"] for r in rows)
print(f"isolated roots: {tot}; with det J = 0 (relative |det J| < 1e-12): {sum(r['detJ_zero'] for r in rows)}; "
      f"smallest relative |det J| at a root: {min(r['rel_detJ_min'] for r in rows):.2e}; "
      f"largest relative |det J| at a corank-two endpoint: {max(r['locus_rel_detJ_max'] for r in rows if r['locus_rel_detJ_max'] is not None):.2e}")
chk = [c for r in rows for c in r["mp_check"]]
print(f"50-digit refinement of {len(chk)} critical roots: largest relative change of the relative |det J| {max(c['relative_change'] for c in chk):.1e}, "
      f"largest relative shift of a root {max(c['root_shift'] for c in chk):.1e}")
print("roots with sigma_min(J)/sigma_max(J) below 1e-8, 1e-7, 1e-6, 1e-5:",
      [sum(r["sv_ratio_below"][k] for r in rows) for k in ("1e-08", "1e-07", "1e-06", "1e-05")])
print("done")
