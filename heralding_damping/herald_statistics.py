"""Exact herald statistics, also with imperfect detection, for pure Gaussian generators A = Lambda B Lambda (theta = ln X).

The herald generating function of the damped state is <prod_j t_j^{k_j}> = [F(X)/F(X o t)]^{1/2},
F(Y) = det(I - B K_Y B^dag K_Y), K_Y = diag(1, Y).  F is a polynomial of degree <= 2 in every Y_j; its
coefficients are obtained once per B from values on {-1,0,1}^m.  Detector loss eta replaces t by 1 - eta + eta t,
so P(t) = F(X o (a + b t)) with a = 1 - eta, b = eta, whose coefficients follow by exact substitution.
The coefficients of P(t)^(-1/2) follow from the Euler-operator recursion P E(G) = alpha E(P) G (alpha = -1/2):
    G_k = [P_0 |k|]^(-1) sum_{0 != l <= k} ((alpha + 1)|l| - |k|) P_l G_{k-l}.
Dark counts: convolution with independent Poisson(delta) per detector.
"""
import sys, itertools, math
import numpy as np
from .core import eq2_matrix, damped_matrix, sigma_max, admissible, mean_photon_numbers

_T = np.linalg.inv(np.vander(np.array([-1.0, 0.0, 1.0]), 3, increasing=True))
_FCACHE = {}

def F_coefficients(B):
    key = (B.shape, B.tobytes())
    if key in _FCACHE:
        return _FCACHE[key]
    m = B.shape[0] - 1
    vals = np.zeros((3,) * m, dtype=complex)
    nodes = np.array([-1.0, 0.0, 1.0])
    for idx in itertools.product(range(3), repeat=m):
        Y = nodes[list(idx)]
        K = np.diag(np.concatenate(([1.0], Y)))
        vals[idx] = np.linalg.det(np.eye(m + 1) - B @ K @ B.conj().T @ K)
    C = vals
    for ax in range(m):
        C = np.moveaxis(np.tensordot(_T, np.moveaxis(C, ax, 0), axes=(1, 0)), 0, ax)
    C = np.real(C)   # F is real for real Y
    _FCACHE[key] = C
    return C

def P_coefficients(B, X, eta):
    """Coefficients of P(t) = F(X o (1 - eta + eta t))."""
    C = F_coefficients(B)
    m = C.ndim
    eta = np.broadcast_to(np.asarray(eta, float), (m,))
    out = C
    for j in range(m):
        a, b, x = 1 - eta[j], eta[j], X[j]
        T = np.array([[1.0, 0.0, 0.0],
                      [x * a, x * b, 0.0],
                      [x * x * a * a, 2 * x * x * a * b, x * x * b * b]])   # row i -> coefficients of t^l in (x(a+bt))^i
        out = np.moveaxis(np.tensordot(np.moveaxis(out, j, 0), T, axes=([0], [0])), -1, j)
    return out

def inv_sqrt_series(P, shape, alpha=-0.5):
    m = P.ndim
    G = np.zeros(shape)
    P0 = P[(0,) * m]
    G[(0,) * m] = P0 ** alpha
    nz = [l for l in itertools.product(range(3), repeat=m) if l != (0,) * m and P[l] != 0.0]
    Pl = [P[l] for l in nz]; Ll = [sum(l) for l in nz]
    maxdeg = sum(s - 1 for s in shape)
    idx_by_deg = {}
    for k in np.ndindex(*shape):
        idx_by_deg.setdefault(sum(k), []).append(k)
    for d in range(1, maxdeg + 1):
        for k in idx_by_deg.get(d, []):
            acc = 0.0
            for l, pl, ll in zip(nz, Pl, Ll):
                if all(l[i] <= k[i] for i in range(m)):
                    acc += ((alpha + 1) * ll - d) * pl * G[tuple(k[i] - l[i] for i in range(m))]
            G[k] = acc / (P0 * d)
    return G

def pgf_array(B, theta, nmax, eta=1.0):
    X = np.exp(np.asarray(theta, float))
    m = len(X)
    shape = tuple(int(k) + 1 for k in nmax)
    P = P_coefficients(B, X, eta)
    G = inv_sqrt_series(P, shape)
    FX = float(np.sum(F_coefficients(B) * np.prod(np.meshgrid(*[X[j] ** np.arange(3) for j in range(m)], indexing="ij"), axis=0)))
    return np.sqrt(FX) * G

def dark(p, delta):
    shape = p.shape
    out = p.copy()
    for ax, s in enumerate(shape):
        k = np.arange(s)
        pois = np.exp(-delta) * delta ** k / np.array([math.factorial(int(i)) for i in k], dtype=float)
        out = np.apply_along_axis(lambda v: np.convolve(v, pois)[:s], ax, out)
    return out

def lnp(B, theta, n, eta=1.0, delta=0.0, cap=1.0):
    theta = np.asarray(theta, float)
    if not admissible(B, theta, cap=cap):
        return -np.inf
    p = pgf_array(B, theta, n, eta)
    if delta > 0:
        p = dark(p, delta)
    v = p[tuple(int(k) for k in n)]
    return float(np.log(v)) if v > 0 else -np.inf
