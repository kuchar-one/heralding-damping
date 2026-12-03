"""Several local maxima of p_S when sigma_max is fixed at mu instead of bounded by it (Suppl. Sec. S3, Equality bound).

Real B of the form (7) with s_1 = -0.3427, s_2 = 0.5129, nu_12 = -1.5773 and the pattern (1, 3).  The unbounded optimum
needs 12.1 dB; with sigma_max fixed at mu = 0.9639 (17.4 dB) the feasible set is the boundary of Omega_mu, which is not
convex.  The boundary is parametrized by d = theta_1 - theta_2: along the direction (1, 1), sigma_max is convex in the
common shift and tends to |B_00| = 0, so it increases and crosses mu exactly once (bisection).  ln p_S along the
boundary has two local maxima, separated by a local minimum at the corner of Omega_mu where the two largest singular
values both equal mu.  Output: bounded_equality.log."""
import math
import numpy as np
from scipy.optimize import minimize_scalar

from heralding_damping import eq2_matrix, maximize, damped_matrix, sigma_max, log_pS
from heralding_damping.capped_tools import dB_from_sigma
from heralding_damping.weights import log_weight

s1, s2, nu, mu = -0.3427, 0.5129, -1.5773, 0.9639
n = np.array([1.0, 3.0])
B = eq2_matrix([s1, s2], {(0, 1): nu}).real.astype(complex)
lnW = log_weight(B, None, (1, 3))

th, val, info = maximize(B, n)
sm = sigma_max(damped_matrix(B, th)[0])
print(f"unbounded optimum: theta* = ({th[0]:.4f}, {th[1]:.4f}), p_S^max = {math.exp(lnW + val):.6e}, "
      f"sigma_max = {sm:.6f} ({dB_from_sigma(sm):.3f} dB)")
print(f"fixed sigma_max = mu = {mu} ({dB_from_sigma(mu):.3f} dB)")


def boundary(d):
    lo, hi = -60.0, 20.0
    for _ in range(80):
        t = 0.5 * (lo + hi)
        if sigma_max(damped_matrix(B, np.array([t + d / 2, t - d / 2]))[0]) < mu:
            lo = t
        else:
            hi = t
    return np.array([lo + d / 2, lo - d / 2])


def f(d):
    t = boundary(d)
    return lnW + log_pS(B, n, t), t, np.linalg.svd(damped_matrix(B, t)[0], compute_uv=False)


ds = np.linspace(-8, 8, 1601)
vals = np.array([f(d)[0] for d in ds])
imax = [i for i in range(1, len(ds) - 1) if vals[i] > vals[i - 1] and vals[i] > vals[i + 1]]
imin = [i for i in range(1, len(ds) - 1) if vals[i] < vals[i - 1] and vals[i] < vals[i + 1]]
maxima = []
for i in imax:
    r = minimize_scalar(lambda d: -f(d)[0], bracket=(ds[i - 1], ds[i], ds[i + 1]), tol=1e-12)
    v, t, sv = f(r.x)
    maxima.append(v)
    print(f"local maximum on the boundary: theta = ({t[0]:.4f}, {t[1]:.4f}), ln p_S = {v:.6f}, "
          f"singular values {np.round(sv, 6)}")
for i in imin:
    r = minimize_scalar(lambda d: f(d)[0], bracket=(ds[i - 1], ds[i], ds[i + 1]), tol=1e-12)
    v, t, sv = f(r.x)
    print(f"local minimum between them: theta = ({t[0]:.4f}, {t[1]:.4f}), ln p_S = {v:.6f}, "
          f"sigma_1 - sigma_2 = {sv[0] - sv[1]:.1e}")
print(f"number of local maxima: {len(maxima)}; ratio of their heights: {math.exp(max(maxima) - min(maxima)):.4f}")
