"""Helpers of scripts/applications/: published sources given as circuits, their exact heralding probabilities, the
damping optimum with and without a squeezing bound, and the heralded state registered by lossy detectors.

A source is a pure Gaussian state of the modes 0, ..., m (mode 0 the signal),
|G~> = exp(1/2 a^dag A a^dag + beta . a^dag)|0>, as in Eq. (1) of the paper.  Unlike the form (7), the matrices here
come from circuits and have A_00 != 0 in general.  Circuits are built as real symplectic matrices in the ordering
(x_1, ..., x_N, p_1, ..., p_N) with hbar = 2 (vacuum covariance = identity, a = (x + i p)/2), and A is derived from
the second moments, so that no sign convention of a squeezing operator enters.
"""
import numpy as np
from numba import njit
from scipy.special import comb

from . import core

DB = 20.0 / np.log(10.0)          # squeezing in dB per unit of the squeezing parameter r (10 log10 e^{2r})


def dB_of_sigma(s):
    """Squeezing in dB of a normal mode with the singular value s = tanh r."""
    s = np.asarray(s, dtype=float)
    return 10.0 * np.log10((1 + s) / (1 - s))


def sigma_of_dB(d):
    """Singular value tanh r of a normal mode squeezed by d dB."""
    return np.tanh(np.asarray(d, dtype=float) / DB)


def squeezings_dB(A):
    """Normal-mode squeezings (dB) of the source with the matrix A, in descending order."""
    return dB_of_sigma(np.linalg.svd(A, compute_uv=False))


# ------------------------------------------------------------------ circuits (symplectic matrices, xxpp, hbar = 2)
def embed(S, modes, N):
    """The symplectic matrix S of len(modes) modes acting on these modes of N modes."""
    k = len(modes)
    out = np.eye(2 * N)
    idx = list(modes) + [N + j for j in modes]
    out[np.ix_(idx, idx)] = np.asarray(S).reshape(2 * k, 2 * k)
    return out


def squeezer(r):
    """x -> e^{-r} x, p -> e^{r} p."""
    return np.diag([np.exp(-r), np.exp(r)])


def beam_splitter(theta):
    """Real beam splitter with the transmission amplitude cos(theta): a_1 -> cos a_1 - sin a_2, a_2 -> sin a_1 + cos a_2."""
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    return np.block([[R, np.zeros((2, 2))], [np.zeros((2, 2)), R]])


def two_mode_squeezer(r):
    """Two-mode squeezer (parametric amplifier) with the gain cosh r: a_1 -> cosh(r) a_1 + sinh(r) a_2^dag."""
    c, s = np.cosh(r), np.sinh(r)
    return np.block([[np.array([[c, s], [s, c]]), np.zeros((2, 2))], [np.zeros((2, 2)), np.array([[c, -s], [-s, c]])]])


def matrix_from_covariance(cov, mean=None):
    """(A, beta) of the pure Gaussian state with the covariance matrix cov and the mean vector mean."""
    cov = np.asarray(cov, dtype=float)
    N = cov.shape[0] // 2
    xx, xp, px, pp = cov[:N, :N], cov[:N, N:], cov[N:, :N], cov[N:, N:]
    M = (xx - pp + 1j * (xp + px)) / 4.0                    # <a_j a_k>
    C = (xx + pp + 1j * (xp - px)) / 4.0 - np.eye(N) / 2.0  # <a_j^dag a_k>
    A = M @ np.linalg.inv(C + np.eye(N))                    # M = A (I - A^* A)^{-1}, C + I = (I - A^* A)^{-1}
    A = (A + A.T) / 2.0
    beta = None
    if mean is not None and np.any(np.asarray(mean) != 0):
        mean = np.asarray(mean, dtype=float)
        alpha = (mean[:N] + 1j * mean[N:]) / 2.0
        beta = alpha - A @ alpha.conj()
    return A, beta


def source_from_circuit(S, signal, heralds, mean=None):
    """(A, beta) of the state S|0> with the signal mode first and the heralding modes in the given order."""
    A, beta = matrix_from_covariance(S @ S.T, mean)
    idx = [signal] + list(heralds)
    return A[np.ix_(idx, idx)], (None if beta is None else beta[idx])


# ------------------------------------------------------------------ exact Fock amplitudes and heralding probability
@njit(cache=True)
def _amplitudes(A, b, dims):
    d = len(dims)
    strides = np.ones(d, np.int64)
    for i in range(d - 2, -1, -1):
        strides[i] = strides[i + 1] * dims[i + 1]
    size = strides[0] * dims[0]
    psi = np.zeros(size, np.complex128)
    psi[0] = 1.0
    idx = np.zeros(d, np.int64)
    for flat in range(1, size):
        rem = flat
        for i in range(d):
            idx[i] = rem // strides[i]
            rem -= idx[i] * strides[i]
        i0 = 0
        for i in range(d):
            if idx[i] > 0:
                i0 = i
                break
        base = flat - strides[i0]
        val = b[i0] * psi[base]
        for j in range(d):
            aj = idx[j] - (1 if j == i0 else 0)
            if aj > 0 and A[i0, j] != 0:
                val += A[i0, j] * np.sqrt(aj) * psi[base - strides[j]]
        psi[flat] = val / np.sqrt(idx[i0])
    return psi


def amplitudes(A, beta, dims):
    """<k|G~> for all photon numbers k_j < dims[j], by the recursion
    sqrt(k_i) psi(k) = beta_i psi(k - e_i) + sum_j A_ij sqrt((k - e_i)_j) psi(k - e_i - e_j)."""
    A = np.ascontiguousarray(A, dtype=np.complex128)
    b = np.zeros(A.shape[0], np.complex128) if beta is None else np.ascontiguousarray(beta, dtype=np.complex128)
    dims = np.asarray(dims, np.int64)
    return _amplitudes(A, b, dims).reshape(tuple(int(x) for x in dims))


def _log_norm(A, beta=None):
    return core.log_norm(np.asarray(A, dtype=complex), None if beta is None else np.asarray(beta, dtype=complex))


def heralded(A, beta, n, tol=1e-12):
    """Heralding probability of the pattern n with ideal detection and the normalized heralded state (Fock amplitudes).
    The cutoff of the signal mode is doubled until the neglected tail is below tol."""
    n = [int(x) for x in n]
    N = sum(n)
    exact = abs(A[0, 0]) == 0 and (beta is None or abs(beta[0]) == 0)    # then the signal holds at most N photons
    K0 = N if exact else max(2 * N + 20, 40)
    while True:
        vec = amplitudes(A, beta, (K0 + 1,) + tuple(x + 1 for x in n))[(slice(None),) + tuple(n)]
        w = np.abs(vec) ** 2
        if exact or w[-max(4, K0 // 8):].sum() <= tol * w.sum() or K0 > 4000:
            break
        K0 *= 2
    return float(w.sum() * np.exp(-_log_norm(A, beta))), vec / np.sqrt(w.sum())


# ------------------------------------------------------------------ damping optimum of a given source
def gain(A, n, theta, beta=None):
    """p_S(theta) / p_S(0) for the source (A, beta) damped by theta: exp(n . theta - Phi(theta) + Phi(0))."""
    Ad, bd = core.damped_matrix(np.asarray(A, dtype=complex), theta, beta)
    return float(np.exp(np.dot(n, theta) - _log_norm(Ad, bd) + _log_norm(A, beta)))


def interior_start(A, mu, frac=0.5):
    """theta = c (1, ..., 1) with sigma_max = |A_00| + frac (mu - |A_00|), an interior point of the bounded set
    (core.diagonal_start assumes A_00 = 0)."""
    a00 = abs(A[0, 0])
    if mu <= a00:
        raise ValueError("the squeezing bound is below the squeezing of the heralded state")
    target = a00 + frac * (mu - a00)
    lo, hi = -200.0, 50.0
    while hi - lo > 1e-6:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if core.admissible(A, np.full(A.shape[0] - 1, mid), cap=target) else (lo, mid)
    return np.full(A.shape[0] - 1, lo)


def optimum(A, n, beta=None, bound_dB=None):
    """Damping parameters theta that maximize p_S for the source (A, beta) and the pattern n (n_j >= 1), without a
    bound (Newton's method) or with sigma_max <= the value for bound_dB (barrier method, zero displacement only).
    If the unbounded optimum satisfies the bound, it is returned."""
    A = np.asarray(A, dtype=complex)
    n = np.asarray(n, dtype=float)
    theta, _, info = core.maximize(A, n, b0=beta, theta0=np.zeros(len(n)))
    if not info["converged"]:
        raise RuntimeError("Newton's method did not converge")
    if bound_dB is None:
        return theta
    mu = float(sigma_of_dB(bound_dB))
    if core.sigma_max(core.damped_matrix(A, theta)[0]) <= mu:
        return theta
    if beta is not None:
        raise NotImplementedError("the barrier method is implemented for zero displacement")
    return core.maximize_capped(A, n, mu, theta0=interior_start(A, mu))[0]


# ------------------------------------------------------------------ lossy detectors
class LossyHerald:
    """Heralding probability and fidelity of the heralded state for detectors of efficiency eta_j (Sec. VI), for the
    source (A, beta), the pattern n and all damping parameters theta.

    Damping multiplies the amplitudes <s, k|G~> by exp(theta . k / 2), so with
        W_k = sum_s |<s, k|G~>|^2,     O_k = |<psi_n|<s, k|G~>|^2    (psi_n the normalized state heralded by ideal detection)
    and g_n(k) = prod_j C(k_j, n_j) eta_j^{n_j} (1 - eta_j)^{k_j - n_j},
        p_S(theta) = sum_k g_n(k) W_k e^{theta . k} / <G~|G~>(theta),
        F(theta)   = sum_k g_n(k) O_k e^{theta . k} / sum_k g_n(k) W_k e^{theta . k}.
    The sums run over n_j <= k_j <= n_j + extra, and the signal mode is truncated at K0 photons."""

    def __init__(self, A, beta, n, extra=45, K0=260):
        self.A = np.asarray(A, dtype=complex)
        self.beta = None if beta is None else np.asarray(beta, dtype=complex)
        self.n = tuple(int(x) for x in n)
        T = amplitudes(self.A, self.beta, (K0 + 1,) + tuple(x + extra + 1 for x in self.n))
        self.W = (np.abs(T) ** 2).sum(0)
        target = T[(slice(None),) + self.n]
        self.target = target / np.linalg.norm(target)
        self.O = np.abs(np.tensordot(self.target.conj(), T, axes=(0, 0))) ** 2
        self.k = np.meshgrid(*[np.arange(x + extra + 1) for x in self.n], indexing="ij")
        self.tail = float((np.abs(T[-4:]) ** 2).sum() / (np.abs(T) ** 2).sum())     # truncation of the signal mode

    def response(self, eta):
        """g_n(k) on the grid of arriving photon numbers."""
        eta = np.broadcast_to(np.asarray(eta, dtype=float), (len(self.n),))
        g = np.ones(self.k[0].shape)
        for j, nj in enumerate(self.n):
            k = self.k[j]
            g = g * np.where(k >= nj, comb(k, nj) * eta[j] ** nj * (1 - eta[j]) ** np.clip(k - nj, 0, None), 0.0)
        return g

    def damped(self, theta):
        return core.damped_matrix(self.A, np.asarray(theta, dtype=float), self.beta)

    def evaluate(self, theta, eta):
        """(p_S, F) at the damping theta; (0, nan) outside the admissible set."""
        log_norm = _log_norm(*self.damped(theta))
        if not np.isfinite(log_norm):
            return 0.0, np.nan
        gw = self.response(eta) * np.exp(sum(t * k for t, k in zip(theta, self.k)))
        num = (gw * self.W).sum()
        return float(num * np.exp(-log_norm)), float((gw * self.O).sum() / num)

    def squeezing_dB(self, theta):
        return float(dB_of_sigma(core.sigma_max(self.damped(theta)[0])))
