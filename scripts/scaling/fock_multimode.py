"""The Fock state |N>, N = sum_j n_j, from a two-mode squeezed vacuum whose idler mode is split evenly into m heralding
modes (Sec. V A, Eq. (23)).  In the form (7) of the paper this source has s_j = nu_jk = 0, and

    p_S = (1 - sum_j X_j) N! prod_j X_j^{n_j} / n_j!,      X_j* = n_j / (N + 1),
    p_S^max = N! / (N + 1)^{N + 1} prod_j n_j^{n_j} / n_j!,            [Eq. (fockm)]
    Sigma* = diag(n) + n n^T,   det Sigma* = (N + 1) prod_j n_j.

Checked against Newton's method (heralding_damping.maximize) with the exact weight W_n (weights.py) for m = 1..4.
Printed: the ratio of 1/p_S^max to the estimate [(2 pi)^m det Sigma*]^{1/2} of Eq. (clt), which tends to
e/sqrt(2 pi) = 1.0844 for large n_j and every m, and the log-log slope d ln(1/p_S^max) / d ln n for the pattern
(n, ..., n), which tends to (m + 1)/2.  Output: fock_multimode.log."""
import math
import numpy as np

from heralding_damping import eq2_matrix, maximize, damped_matrix, photon_covariance, log_pS
from heralding_damping.weights import log_weight


def ln_pmax(n):
    n = np.asarray(n, int)
    N = int(n.sum())
    return math.lgamma(N + 1) - (N + 1) * math.log(N + 1) + sum(k * math.log(k) - math.lgamma(k + 1) for k in n)


print("closed form against Newton's method")
worst = 0.0
for n in [(1,), (5,), (40,), (1, 1), (3, 2), (7, 1), (2, 2, 2), (1, 3, 5), (4, 4, 4), (2, 1, 3, 2), (3, 3, 3, 3)]:
    m = len(n)
    B = eq2_matrix(np.zeros(m))
    th, val, info = maximize(B, np.array(n, float))
    lnp = log_weight(B, None, n) + log_pS(B, np.array(n, float), th)
    N = sum(n)
    Xc = np.array(n) / (N + 1)
    S = photon_covariance(damped_matrix(B, th)[0])[1:, 1:]
    Sc = np.diag(n) + np.outer(n, n)
    d1 = abs(lnp - ln_pmax(n))
    d2 = float(np.max(np.abs(np.exp(th) - Xc)))
    d3 = float(np.max(np.abs(S - Sc)) / np.max(Sc))
    d4 = abs(np.linalg.det(S) / ((N + 1) * np.prod(n)) - 1)
    worst = max(worst, d1, d2, d3, d4)
    print(f"  n = {n}: ln p_S^max = {lnp:.12f} (closed form {ln_pmax(n):.12f}), max|X - n/(N+1)| = {d2:.1e}, "
          f"Sigma* rel. dev. {d3:.1e}, det rel. dev. {d4:.1e}, Newton steps {info['iterations_total']}")
print(f"  largest deviation: {worst:.1e}")

print(f"ratio of 1/p_S^max to the estimate [(2 pi)^m det Sigma*]^(1/2); e/sqrt(2 pi) = {math.e / math.sqrt(2 * math.pi):.6f}")
for m in (1, 2, 3, 4):
    out = []
    for k in (1, 5, 50, 5000):
        n = [k] * m
        N = k * m
        est = 0.5 * (m * math.log(2 * math.pi) + math.log(N + 1) + m * math.log(k))
        out.append(f"n = {k}: {math.exp(-ln_pmax(n) - est):.4f}")
    print(f"  m = {m}: " + ", ".join(out))

print("log-log slope d ln(1/p_S^max)/d ln n for the pattern (n, ..., n); (m + 1)/2 for large n")
for m in (1, 2, 3, 4):
    out = []
    for k in (2, 4, 10, 1000):
        e = (ln_pmax([k] * m) - ln_pmax([k + 1] * m)) / math.log((k + 1) / k)
        out.append(f"n = {k}..{k + 1}: {e:.3f}")
    print(f"  m = {m}: " + ", ".join(out) + f"   [(m+1)/2 = {(m + 1) / 2}]")
