"""Tools for the bounded-squeezing study. theta_j = ln X_j, A = Lambda B Lambda."""
import sys
import numpy as np
from .core import (eq2_matrix, damped_matrix, mean_photon_numbers, maximize, maximize_capped,
                               log_pS, sigma_max)

def mu_from_dB(dB):
    g = 10 ** (dB / 10)            # e^{2 r_max}
    return (g - 1) / (g + 1)       # tanh r_max

def dB_from_sigma(s):
    return 10 * np.log10((1 + s) / (1 - s))

def takagi_block(A, idx):
    """Takagi vectors (columns) for the singular values with indices idx (possibly degenerate).
    Returns U_D with A U_D^* = U_D diag(s)."""
    U, s, Vh = np.linalg.svd(A)
    V = U[:, idx]
    sig = s[idx].mean()
    M = V.conj().T @ A @ V.conj() / sig          # symmetric, (approximately) unitary on the block
    M = 0.5 * (M + M.T)
    R, S = M.real, M.imag
    rng = np.random.default_rng(0)
    c = rng.normal()
    w, O = np.linalg.eigh(R + c * S)              # R and S commute: common real orthogonal eigenbasis
    D = O.T @ M @ O                               # diagonal unitary
    phases = np.angle(np.diag(D))
    W = O * np.exp(0.5j * phases)
    UD = V @ W
    return UD, s[idx]

def kkt_fit(B, theta, n, mu, degenerate_tol=1e-6):
    """KKT analysis at a capped optimum. Nondegenerate: g_j = xi |U_j1|^2.
    Degenerate (s1 - s2 < tol): g_j = sum_kl Xi_kl Re(U*_jk U_jl), Xi real symmetric psd."""
    A = damped_matrix(B, theta)[0]
    s = np.linalg.svd(A, compute_uv=False)
    g = np.asarray(n, float) - mean_photon_numbers(A)[1:]
    deg = (s[0] - s[1]) < degenerate_tol
    if not deg:
        UD, _ = takagi_block(A, [0])
        w = np.abs(UD[1:, 0]) ** 2
        xi = float(np.dot(w, g) / np.dot(w, w))
        res = float(np.linalg.norm(g - xi * w) / max(np.linalg.norm(g), 1e-300))
        return dict(degenerate=False, xi=xi, rel_residual=res, gap=float(s[0] - s[1]), s1=float(s[0]))
    UD, _ = takagi_block(A, [0, 1])
    u1, u2 = UD[1:, 0], UD[1:, 1]
    b1, b2, b3 = np.abs(u1) ** 2, np.abs(u2) ** 2, 2 * np.real(np.conj(u1) * u2)
    Bm = np.stack([b1, b2, b3], axis=1)
    coef, *_ = np.linalg.lstsq(Bm, g, rcond=None)
    Xi = np.array([[coef[0], coef[2]], [coef[2], coef[1]]])
    res = float(np.linalg.norm(g - Bm @ coef) / max(np.linalg.norm(g), 1e-300))
    ev = np.linalg.eigvalsh(Xi)
    return dict(degenerate=True, Xi_eigs=ev.tolist(), xi=float(np.trace(Xi)), rel_residual=res,
                gap=float(s[0] - s[1]), s1=float(s[0]), rank_of_basis=int(np.linalg.matrix_rank(Bm, tol=1e-10)))

def random_instance(rng, m, kind):
    if kind == "complex":
        s = (rng.normal(size=m) + 1j * rng.normal(size=m)) / np.sqrt(2)
        nu = (rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))) / np.sqrt(2)
    else:
        s = rng.normal(size=m)
        nu = rng.normal(size=(m, m))
    return eq2_matrix(s, nu), rng.integers(1, 10, size=m).astype(float)
