"""Checks of lossy_nb, the compiled evaluator used by the detection scans, for two and three heralding modes with detector
loss and dark counts: ln p_S against the NumPy reference herald_statistics.lnp, and the exact gradient and Hessian
(Louis identity, Appendix E) against Richardson-extrapolated central differences.  Random complex and real sources,
points at distances 8, 1 and 1e-3 inside the boundary of Omega along a random direction.  Prints the largest relative
deviations."""
import sys, os
import numpy as np
from heralding_damping import herald_statistics as hs
from heralding_damping import lossy_nb as L
from heralding_damping import eq2_matrix, admissible

rng = np.random.default_rng(5)


def richardson_gradient(f, th, h):
    g = np.zeros(len(th))
    for i, e in enumerate(np.eye(len(th))):
        d1 = (f(th + h * e) - f(th - h * e)) / (2 * h)
        d2 = (f(th + h / 2 * e) - f(th - h / 2 * e)) / h
        g[i] = (4 * d2 - d1) / 3
    return g


worst = {depth: dict(value=0.0, gradient=0.0, hessian=0.0) for depth in (8.0, 1.0, 1e-3)}
for trial in range(60):
    m = int(rng.choice([2, 3]))
    s = rng.normal(size=m) + 1j * rng.normal(size=m)
    nu = rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))
    if rng.random() < 0.4:
        s, nu = s.real, nu.real
    B = eq2_matrix(s, nu)
    n = tuple(int(v) for v in rng.integers(1, 7 if m == 2 else 4, size=m))
    eta = float(rng.choice([0.1, 0.3, 0.7, 0.95, 1.0]))
    delta = float(rng.choice([0.0, 0.0, 0.02, 0.5]))
    lo, hi, g = -40.0, 10.0, rng.normal(size=m)          # boundary of Omega along the line t + g
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if admissible(B, mid + g):
            lo = mid
        else:
            hi = mid
    for depth in (8.0, 1.0, 1e-3):
        th = lo + g - depth
        w = worst[depth]
        a = L.lnp(B, th, n, eta, delta)
        b = hs.lnp(B, th, n, eta, delta)
        w["value"] = max(w["value"], abs(a - b) / max(1.0, abs(b)))
        f0, gr, H = L.full(B, th, n, eta, delta)
        h = min(1e-3, depth / 32)
        gnum = richardson_gradient(lambda t: L.lnp(B, t, n, eta, delta), th, h)
        Hnum = np.array([richardson_gradient(lambda t: L.full(B, t, n, eta, delta)[1][k], th, h) for k in range(m)])
        w["gradient"] = max(w["gradient"], np.max(np.abs(gr - gnum)) / max(1.0, np.max(np.abs(gr))))
        w["hessian"] = max(w["hessian"], np.max(np.abs(H - Hnum)) / max(1.0, np.max(np.abs(H))))
print("60 random sources, m = 2 and 3, eta in [0.1, 1], mean dark counts in [0, 0.5]; largest relative deviations")
print("distance to boundary   ln p_S vs herald_statistics   gradient vs differences   Hessian vs differences")
for depth, w in worst.items():
    print(f"{depth:>20g}   {w['value']:>27.1e}   {w['gradient']:>23.1e}   {w['hessian']:>22.1e}")
