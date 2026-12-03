"""Displacement under a squeezing bound (Appendix D).

1. One heralding mode with s_1 = 0 and the displacement b = (0, b_1), which heralds photon-added coherent states:
       p_S = (1 - X) X^n exp[-X |b_1|^2 / (1 - X)] sum_j C(n, j) |b_1|^(2j) / j!      [Eq. (pacs)]
   checked against heralding_damping.log_pS with the exact weight (weights.py) and against a truncated Fock space.
   At 10 dB (mu = 9/11) the bound is active for n = 80 and b_1 = 0, 1, 3, and ln(1/p_S^max(mu)) is printed, with the
   increments of ln(1/p_S^max(mu)) per photon at larger n against 2 ln(1/mu) and the ratio of the sum to
   e^(2 |b_1| sqrt(n)) n^(-1/4).
2. The bound of Proposition 3 with displacement [Eq. (expbound-disp)],
       p_S <= z^(-N) [(1 - mu^2)/(1 - mu^2 z^2)]^((m+1)/2) exp[z |beta|^2 / (1 - z mu)],  1 <= z < 1/mu,
   for these optima and for random displaced sources with two heralding modes at random points of Omega_mu.
Output: pacs_bounded.log."""
import math
import numpy as np
from math import comb, factorial
from scipy.optimize import minimize_scalar

from heralding_damping import eq2_matrix, log_pS, damped_matrix, sigma_max, admissible
from heralding_damping.capped_tools import mu_from_dB
from heralding_damping.weights import log_weight


def lsum(n, b1):
    """ln sum_j C(n, j) |b1|^(2j) / j!"""
    terms = [math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + 2 * j * math.log(abs(b1)) - math.lgamma(j + 1)
             for j in range(n + 1)] if b1 != 0 else [0.0]
    mx = max(terms)
    return mx + math.log(sum(math.exp(t - mx) for t in terms))


def ln_pacs(X, n, b1):
    return math.log(1 - X) + n * math.log(X) - X * abs(b1) ** 2 / (1 - X) + lsum(n, b1)


def ln_pacs_fock(X, n, b1, K=160):
    """|G~> = exp(sqrt(X) a_1^dag (a_0^dag + b_1))|0>: p(k_1 = n) from the amplitudes of the truncated Fock space."""
    w = np.zeros(K)
    for k1 in range(K):
        w[k1] = X ** k1 * sum(comb(k1, k) ** 2 * abs(b1) ** (2 * (k1 - k)) * factorial(k) / factorial(k1) for k in range(k1 + 1))
    return math.log(w[n] / w.sum())


print("Eq. (pacs) against the library and against a truncated Fock space")
for X, n, b1 in [(0.3, 2, 0.7), (0.5, 4, 1.3), (0.6, 5, 0.4), (0.4, 8, 2.0)]:
    B = eq2_matrix([0.0])
    th = np.array([math.log(X)])
    lib = log_weight(B, np.array([0, b1], complex), (n,)) + log_pS(B, np.array([n], float), th, b0=np.array([0, b1], complex))
    print(f"  X = {X}, n = {n}, b1 = {b1}: closed form {ln_pacs(X, n, b1):.12f}, library {lib:.12f}, "
          f"Fock space {ln_pacs_fock(X, n, b1):.12f}")

mu = mu_from_dB(10.0)
L = math.log(1 / mu)
print(f"10 dB: mu = {mu:.6f} = 9/11, 2 ln(1/mu) = {2 * L:.4f}")
for b1 in (0.0, 1.0, 3.0):
    n = 80
    # unbounded optimum: ln p_S is concave in theta = ln X (Theorem 1), maximized by a bounded scalar search
    r = minimize_scalar(lambda t: -ln_pacs(math.exp(t), n, b1), bounds=(-30.0, -1e-9), method="bounded",
                        options={"xatol": 1e-12})
    Xstar = math.exp(r.x)
    active = Xstar > mu ** 2
    lnp = ln_pacs(min(Xstar, mu ** 2), n, b1)
    inc = []
    for a, c in ((80, 160), (320, 640), (1280, 2560)):
        inc.append((ln_pacs(mu ** 2, a, b1) - ln_pacs(mu ** 2, c, b1)) / (c - a))
    ratio = [math.exp(lsum(k, b1) - 2 * abs(b1) * math.sqrt(k) + 0.25 * math.log(k)) for k in (100, 1000, 10000)] if b1 else []
    print(f"  b1 = {b1}: unbounded optimum X* = {Xstar:.4f} (bound active: {active}), ln(1/p_S^max(mu)) at n = 80: {-lnp:.3f}; "
          f"increments per photon at the bound for n = 80-160, 320-640, 1280-2560: " + ", ".join(f"{x:.4f}" for x in inc)
          + (f"; sum / [e^(2 b1 sqrt n) n^(-1/4)] at n = 100, 1000, 10000: " + ", ".join(f"{r:.4f}" for r in ratio)
             + f" (limit e^(-b1^2/2)/(2 sqrt(pi b1)) = {math.exp(-b1 ** 2 / 2) / (2 * math.sqrt(math.pi * b1)):.4f})" if b1 else ""))


def rhs(N, m, mu, beta2, z):
    return -N * math.log(z) + 0.5 * (m + 1) * math.log((1 - mu ** 2) / (1 - mu ** 2 * z ** 2)) + z * beta2 / (1 - z * mu)


def best_rhs(N, m, mu, beta2):
    """Minimum over 1 <= z < 1/mu of the logarithm of the right-hand side (convex in ln z)."""
    r = minimize_scalar(lambda u: rhs(N, m, mu, beta2, math.exp(u)), bounds=(0.0, math.log(1 / mu) * (1 - 1e-12)),
                        method="bounded", options={"xatol": 1e-12})
    return min(r.fun, rhs(N, m, mu, beta2, 1.0))


print("Eq. (expbound-disp): ln p_S against the minimum over z of the logarithm of the right-hand side")
for b1 in (0.0, 1.0, 3.0):
    n = 80
    print(f"  photon-added coherent state, b1 = {b1}, n = 80 at X = mu^2: ln p_S = {ln_pacs(mu ** 2, n, b1):.3f}, "
          f"bound {best_rhs(n, 1, mu, mu ** 2 * b1 ** 2):.3f}")
rng = np.random.default_rng(20261025)
worst, count = -np.inf, 0
for trial in range(300):
    s = (rng.normal(size=2) + 1j * rng.normal(size=2)) / math.sqrt(2)
    nu = (rng.normal() + 1j * rng.normal()) / math.sqrt(2)
    b = np.concatenate([[0.0], (rng.normal(size=2) + 1j * rng.normal(size=2))]).astype(complex)
    B = eq2_matrix(s, {(0, 1): nu})
    n = tuple(int(x) for x in rng.integers(1, 5, size=2))
    dB = rng.uniform(3, 20)
    mu_t = mu_from_dB(dB)
    th = rng.uniform(-6, 1, size=2)
    A = damped_matrix(B, th)[0]
    # scale into Omega_mu along the diagonal if necessary
    while sigma_max(damped_matrix(B, th)[0]) > mu_t:
        th = th - 0.25
    A, beta = damped_matrix(B, th, b)
    lnp = log_weight(B, b, n) + log_pS(B, np.array(n, float), th, b0=b)
    bound = best_rhs(sum(n), 2, mu_t, float(np.real(np.vdot(beta, beta))))
    worst = max(worst, lnp - bound)
    count += 1
print(f"  {count} random displaced sources with m = 2, bounds 3-20 dB, patterns 1 <= n_j <= 4: "
      f"largest ln p_S - ln(bound) = {worst:.3f} (must be <= 0)")
