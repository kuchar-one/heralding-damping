"""Brute-force Fock amplitudes of the Gaussian state exp(1/2 a^dag A a^dag + beta.a^dag)|0> on a truncated Fock grid
(reference implementation used by scripts/checks/verify.py and by some scripts of the examples)."""
import numpy as np


def _adag(v, mode, dims):
    out = np.zeros_like(v)
    n = dims[mode]
    src = [slice(None)] * v.ndim; src[mode] = slice(0, n - 1)
    dst = [slice(None)] * v.ndim; dst[mode] = slice(1, n)
    shp = [1] * v.ndim; shp[mode] = n - 1
    out[tuple(dst)] = v[tuple(src)] * np.sqrt(np.arange(1, n)).reshape(shp)
    return out


def fock_amplitudes(A, beta, cutoffs):
    """<m|exp(1/2 a^dag A a^dag + beta.a^dag)|0> on a Fock grid (exact below the cutoffs)."""
    nm = len(cutoffs); dims = tuple(cutoffs)
    term = np.zeros(dims, dtype=complex); term[(0,) * nm] = 1.0
    total = term.copy()
    for k in range(1, sum(cutoffs) + 2):
        new = np.zeros(dims, dtype=complex)
        for j in range(nm):
            for l in range(nm):
                if A[j, l] != 0:
                    new += 0.5 * A[j, l] * _adag(_adag(term, l, dims), j, dims)
            if beta is not None and beta[j] != 0:
                new += beta[j] * _adag(term, j, dims)
        term = new / k
        if not np.any(term):
            break
        total += term
    return total
