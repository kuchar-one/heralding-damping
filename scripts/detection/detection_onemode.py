"""m = 1: p_S(theta) unimodal for loss + dark counts (variation-diminishing argument). Numerical check on grids,
plus unimodality of the detector response g(k) = P(n detected | k photons)."""
import numpy as np, math
from heralding_damping.herald_statistics import *
from scipy.stats import binom, poisson
rng = np.random.default_rng(11)
bad_g = 0
for eta in (0.05, 0.3, 0.7, 0.95, 1.0):
    for delta in (0.0, 1e-3, 0.1, 1.0, 5.0):
        for n in (0, 1, 2, 5, 12):
            k = np.arange(0, 400)
            if eta < 1:
                g = np.array([sum(binom.pmf(j, kk, eta) * poisson.pmf(n - j, delta) for j in range(0, min(kk, n) + 1)) if delta > 0 else binom.pmf(n, kk, eta) for kk in k])
            else:
                g = np.array([poisson.pmf(n - kk, delta) if (kk <= n and delta > 0) else float(kk == n) for kk in k])
            d = np.sign(np.diff(g[g > 1e-300]) + 0.0)
            d = d[d != 0]
            changes = np.sum(d[1:] != d[:-1]) if len(d) > 1 else 0
            if changes > 1 or (changes == 1 and d[0] < 0):
                bad_g += 1; print("non-unimodal g:", eta, delta, n)
print("g(k) unimodal in all tested cases" if bad_g == 0 else f"{bad_g} non-unimodal g")
multi = 0; total = 0
for trial in range(300):
    s = complex(rng.normal() * rng.choice([0.2, 1, 3]), rng.normal() * rng.choice([0, 0.2, 1, 3]))
    B = np.array([[0, 1], [1, s]], dtype=complex)
    n = (int(rng.integers(1, 12)),)
    eta = float(rng.choice([0.1, 0.3, 0.6, 0.9, 1.0])); delta = float(rng.choice([0, 1e-3, 0.05, 0.5, 2.0]))
    # grid in theta up to the boundary of Omega
    a, b = -40.0, 10.0
    for _ in range(100):
        mid = 0.5 * (a + b)
        if admissible(B, [mid]): a = mid
        else: b = mid
    th = np.linspace(-30, a - 1e-9, 3000)
    th = np.unique(np.concatenate([th, a - np.logspace(-2, -9, 400)]))
    v = np.array([lnp(B, [t], n, eta, delta) for t in th])
    ok = np.isfinite(v); v = v[ok]
    dv = np.diff(v); sgn = np.sign(dv); sgn = sgn[np.abs(dv) > 1e-9]
    locmax = np.sum((sgn[:-1] > 0) & (sgn[1:] < 0))
    total += 1
    if locmax > 1:
        multi += 1; print("multiple local maxima?", s, n, eta, delta, locmax)
print(f"m=1: {multi} of {total} instances with more than one grid local maximum")
