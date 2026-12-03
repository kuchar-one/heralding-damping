"""Heralded state under detector loss for two heralding modes: Fock amplitudes of the damped source and the fidelity of
the (mixed) heralded state under imperfect detection with the state heralded by ideal detection."""
import numpy as np
from scipy.stats import binom
from . import lossy_nb as L
from .core import damped_matrix


def amplitudes_m2(A, K0, K):
    """c[k0, k1, k2] = <k0,k1,k2|exp(1/2 a^T A a)|0>, k0 <= K0, k1, k2 <= K (A_00 = 0), vectorized recursion over k1."""
    c = np.zeros((K0 + 1, K + 1, K + 1), dtype=complex)
    c[0, 0, 0] = 1.0
    # recursion in mode 2 at k1 = 0, then in mode 1; sqrt(k_j+1) c(k+e_j) = sum_l A_jl sqrt(k_l) c(k-e_l)
    sq = np.sqrt(np.arange(max(K0, K) + 2))
    for k2 in range(0, K + 1):
        if k2 > 0:
            # c(k0, 0, k2) from (k0, 0, k2-1) along j = 2: sqrt(k2) c = A_20 sqrt(k0) c(k0-1,0,k2-1) + A_22 sqrt(k2-1) c(k0,0,k2-2)
            for k0 in range(0, K0 + 1):
                v = 0.0
                if k0 > 0: v += A[2, 0] * sq[k0] * c[k0 - 1, 0, k2 - 1]
                if k2 > 1: v += A[2, 2] * sq[k2 - 1] * c[k0, 0, k2 - 2]
                c[k0, 0, k2] = v / sq[k2]
        for k1 in range(1, K + 1):
            for k0 in range(0, K0 + 1):
                v = 0.0
                if k0 > 0: v += A[1, 0] * sq[k0] * c[k0 - 1, k1 - 1, k2]
                if k1 > 1: v += A[1, 1] * sq[k1 - 1] * c[k0, k1 - 2, k2]
                if k2 > 0: v += A[1, 2] * sq[k2] * c[k0, k1 - 1, k2 - 1]
                c[k0, k1, k2] = v / sq[k1]
    return c

def fidelity(B, theta, n, eta, K=60):
    A = damped_matrix(B, theta)[0]
    N = int(sum(n))
    c = amplitudes_m2(A, N, K)
    ideal = c[:, n[0], n[1]]; ideal = ideal / np.linalg.norm(ideal)
    k = np.arange(K + 1)
    W = np.outer(binom.pmf(n[0], k, eta), binom.pmf(n[1], k, eta))
    ov = np.tensordot(ideal.conj(), c, axes=(0, 0))
    num = np.sum(W * np.abs(ov) ** 2)
    # SLSQP (detection_rate_fidelity.py) also probes points outside the admissible set, where det(I - A A^dag) <= 0 and
    # the source is not normalizable. F is then NaN or infinite, as it should be, and numpy's warnings are suppressed.
    with np.errstate(invalid="ignore", divide="ignore"):
        norm2 = np.real(np.linalg.det(np.eye(3) - A @ A.conj().T)) ** -0.5
        p = np.exp(L.lnp(B, theta, tuple(n), eta, 0.0))
        return float(num / norm2 / p), float(p)
