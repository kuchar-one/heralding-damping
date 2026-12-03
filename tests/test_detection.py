"""Imperfect detection (Sec. VI, Appendix E and Suppl. Sec. S4): the compiled evaluator lossy_nb against the NumPy
reference herald_statistics, its exact gradient and Hessian against finite differences, the ideal-detection limit, and
the several maxima of the source of Fig. 6 (scripts/detection/detection_derivatives.py and detection_profiles.py)."""
import numpy as np
import pytest

from heralding_damping import admissible, eq2_matrix, gradient, hessian, log_pS
from heralding_damping import herald_statistics as hs
from heralding_damping import lossy_nb as L
from heralding_damping.detection_common import analyze
from heralding_damping.weights import log_weight


def boundary_point(rng, B, depth):
    """A point at distance `depth` inside the boundary of Omega along the line t (1, ..., 1) + g."""
    m = B.shape[0] - 1
    lo, hi, g = -40.0, 10.0, rng.normal(size=m)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if admissible(B, mid + g):
            lo = mid
        else:
            hi = mid
    return lo + g - depth


def richardson_gradient(f, th, h):
    g = np.zeros(len(th))
    for i, e in enumerate(np.eye(len(th))):
        d1 = (f(th + h * e) - f(th - h * e)) / (2 * h)
        d2 = (f(th + h / 2 * e) - f(th - h / 2 * e)) / h
        g[i] = (4 * d2 - d1) / 3
    return g


@pytest.mark.parametrize("m", [2, 3])
def test_lossy_nb_against_reference_and_differences(rng, m):
    for trial in range(8):
        s = rng.normal(size=m) + 1j * rng.normal(size=m)
        nu = rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))
        if trial % 3 == 0:
            s, nu = s.real, nu.real
        B = eq2_matrix(s, nu)
        n = tuple(int(v) for v in rng.integers(1, 6 if m == 2 else 4, size=m))
        eta = float(rng.choice([0.1, 0.5, 0.95, 1.0]))
        delta = float(rng.choice([0.0, 0.02, 0.5]))
        for depth in (4.0, 0.5):
            th = boundary_point(rng, B, depth)
            a = L.lnp(B, th, n, eta, delta)
            b = hs.lnp(B, th, n, eta, delta)
            assert abs(a - b) < 1e-9 * max(1.0, abs(b))
            f0, g, H = L.full(B, th, n, eta, delta)
            h = 1e-3
            gnum = richardson_gradient(lambda t: L.lnp(B, t, n, eta, delta), th, h)
            Hnum = np.array([richardson_gradient(lambda t: L.full(B, t, n, eta, delta)[1][k], th, h) for k in range(m)])
            assert np.max(np.abs(g - gnum)) < 1e-6 * max(1.0, np.max(np.abs(g)))
            assert np.max(np.abs(H - Hnum)) < 1e-5 * max(1.0, np.max(np.abs(H)))


def test_ideal_detection_limit(rng):
    """With eta = 1 and no dark counts, lossy_nb agrees with the closed forms: ln p_S = ln W_n + n.theta - ln<G~|G~>,
    gradient n - <n> and Hessian -Sigma."""
    for _ in range(5):
        B = eq2_matrix(rng.normal(size=2) + 1j * rng.normal(size=2), rng.normal(size=(2, 2)))
        n = tuple(int(v) for v in rng.integers(1, 6, size=2))
        th = boundary_point(rng, B, 1.0)
        f0, g, H = L.full(B, th, n, 1.0, 0.0)
        assert abs(f0 - (log_pS(B, np.array(n, float), th) + log_weight(B, None, n))) < 1e-9 * max(1.0, abs(f0))
        assert np.max(np.abs(g - gradient(B, np.array(n, float), th))) < 1e-8
        assert np.max(np.abs(H - hessian(B, np.array(n, float), th))) < 1e-7 * max(1.0, np.max(np.abs(H)))


def test_several_maxima_of_the_source_of_fig6():
    """s_1 = s_2 = -0.5, nu_12 = 5, pattern (4, 4), 16 dB: two mirror-image maxima at eta = 0.3, one above eta_c = 0.367."""
    B = eq2_matrix([-0.5, -0.5], {(0, 1): 5.0})
    low = analyze(B, (4, 4), 0.3, 0.0, 16, symmetric=True)
    high = analyze(B, (4, 4), 0.5, 0.0, 16, symmetric=True)
    assert low["n_max"] == 2 and abs(low["maxima"][0]["lnp"] - low["maxima"][1]["lnp"]) < 1e-8
    assert high["n_max"] == 1
