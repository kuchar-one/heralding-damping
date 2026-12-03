"""Several accepted patterns (ideal detection), s1 = s2 = 0.3, nu12 = 0.2: all local maxima of p_S = p(8,1) + p(1,8) and of
p(3,2) + p(2,3) on a dense grid of Omega, refined by Nelder-Mead and tested with a finite-difference Hessian."""
import numpy as np
from scipy.optimize import minimize
from scipy.ndimage import maximum_filter
from heralding_damping.herald_statistics import pgf_array
from heralding_damping import eq2_matrix, admissible
B = eq2_matrix([0.3, 0.3], {(0, 1): 0.2}).real
def lnsum(th, pats):
    th = np.asarray(th, float)
    if not admissible(B, th):
        return -np.inf
    nmax = tuple(max(p[i] for p in pats) for i in range(2))
    arr = pgf_array(B, th, nmax)
    return float(np.log(sum(arr[p] for p in pats)))
for pats in ([(8, 1), (1, 8)], [(3, 2), (2, 3)]):
    g = np.arange(-6.0, 1.0, 0.05)
    F = np.full((len(g), len(g)), -np.inf)
    for i, a in enumerate(g):
        for j, b in enumerate(g):
            F[i, j] = lnsum((a, b), pats)
    mf = maximum_filter(F, size=3, mode="constant", cval=-np.inf)
    cands = [(g[i], g[j]) for i, j in np.argwhere((F == mf) & np.isfinite(F))]
    found = []
    for c in cands:
        r = minimize(lambda t: -lnsum(t, pats), c, method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-14, maxiter=4000))
        x = r.x; f0 = -r.fun; h = 1e-4
        H = np.zeros((2, 2))
        for k in range(2):
            for l in range(2):
                e1 = np.eye(2)[k] * h; e2 = np.eye(2)[l] * h
                H[k, l] = (lnsum(x + e1 + e2, pats) - lnsum(x + e1 - e2, pats) - lnsum(x - e1 + e2, pats) + lnsum(x - e1 - e2, pats)) / (4 * h * h)
        ev = np.linalg.eigvalsh(H)
        if not any(np.max(np.abs(x - q[0])) < 1e-4 for q in found):
            nmax = tuple(max(p[i] for p in pats) for i in range(2))
            arr = pgf_array(B, x, nmax)
            found.append((x, np.exp(f0), ev, [arr[p] for p in pats]))
    for x, p, ev, contrib in found:
        print(pats, "maximum at", np.round(x, 3).tolist(), "p_S = %.6f" % p, "Hessian eigenvalues", np.round(ev, 4).tolist(), "contributions", ["%.3e" % c for c in contrib])
