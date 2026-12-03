"""Shared helpers of the tests: random sources of the form (7) of the paper and admissible damping parameters."""
import numpy as np
import pytest

from heralding_damping import admissible, damped_matrix, eq2_matrix


def random_eq2(rng, m, real=False):
    """B of the form (7) with s_j and nu_jk circularly symmetric complex Gaussian of variance 1 (or real)."""
    s = rng.normal(size=m) + (0 if real else 1j * rng.normal(size=m))
    nu = rng.normal(size=(m, m)) + (0 if real else 1j * rng.normal(size=(m, m)))
    return eq2_matrix(s / np.sqrt(2), nu / np.sqrt(2))


def feasible_theta(rng, B, smax):
    """theta = c (1, ..., 1) + g with g standard normal and sigma_max(Lambda B Lambda) = smax (bisection in c)."""
    m = B.shape[0] - 1
    g = rng.normal(size=m)
    lo, hi = -200.0, 200.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if admissible(B, mid + g, cap=smax):
            lo = mid
        else:
            hi = mid
    return lo + g


def reference(rng, m, smax=0.4, real=False):
    """A normalizable reference source: a random B damped along the diagonal to sigma_max = smax."""
    B = random_eq2(rng, m, real)
    lo, hi = -200.0, 200.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if admissible(B, np.full(m, mid), cap=smax):
            lo = mid
        else:
            hi = mid
    return damped_matrix(B, np.full(m, lo))[0]


def num_grad(f, x, h=1e-5):
    g = np.zeros_like(x)
    for i in range(len(x)):
        e = np.zeros_like(x)
        e[i] = h
        g[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g


def num_hess(f, x, h=1e-4):
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            ei = np.zeros(n)
            ei[i] = h
            ej = np.zeros(n)
            ej[j] = h
            H[i, j] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h * h)
    return H


@pytest.fixture
def rng():
    return np.random.default_rng(20261203)
