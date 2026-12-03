"""Fast exact herald statistics with detector loss and dark counts for m = 2 and m = 3 heralding modes (numba).

Generator A = Lambda B Lambda, theta = ln X.  The herald PGF is [F(X)/F(X o t)]^(1/2) with
F(Y) = det(I - B K_Y B^dag K_Y); F has degree <= 2 in every Y_j (coefficient array C).  With efficiency eta_j the
detected PGF is F(X)^(1/2) P(t)^(-1/2), P(t) = F(X o (1 - eta + eta t)); the coefficients of P^(-1/2) follow from the
Euler-operator recursion.  Dark counts: independent Poisson(delta_j) added to the detected counts.

Derivatives (Louis identity): grad ln p = E_q[k] - <n>,  Hess ln p = Cov_q(k) - Sigma, where q is the distribution of
the arriving photon numbers given the registered pattern.  E_q moments follow from p^eta at l, l+e_j, l+e_j+e_k via
k C(k,l) = l C(k,l) + (l+1) C(k,l+1).
"""
import itertools
import numpy as np
import numba as nb

_T = np.linalg.inv(np.vander(np.array([-1.0, 0.0, 1.0]), 3, increasing=True))
_cache = {}


def fcoef(B):
    """Real coefficient array C (3,)*m of F(Y) = det(I - B K_Y B^dag K_Y)."""
    key = (B.shape, B.tobytes())
    if key in _cache:
        return _cache[key]
    m = B.shape[0] - 1
    nodes = np.array([-1.0, 0.0, 1.0])
    vals = np.zeros((3,) * m, dtype=complex)
    for idx in itertools.product(range(3), repeat=m):
        K = np.diag(np.concatenate(([1.0], nodes[list(idx)])))
        vals[idx] = np.linalg.det(np.eye(m + 1) - B @ K @ B.conj().T @ K)
    C = vals
    for ax in range(m):
        C = np.moveaxis(np.tensordot(_T, np.moveaxis(C, ax, 0), axes=(1, 0)), 0, ax)
    if np.max(np.abs(C.imag)) > 1e-9 * max(1.0, np.max(np.abs(C.real))):
        raise ValueError("F coefficients not real")
    C = np.ascontiguousarray(C.real)
    _cache[key] = C
    return C


# ----------------------------------------------------------------------------- common numba helpers

@nb.njit(cache=True)
def _tmat(x, eta):
    a = 1.0 - eta
    b = eta
    T = np.zeros((3, 3))
    T[0, 0] = 1.0
    T[1, 0] = x * a
    T[1, 1] = x * b
    T[2, 0] = x * x * a * a
    T[2, 1] = 2.0 * x * x * a * b
    T[2, 2] = x * x * b * b
    return T


@nb.njit(cache=True)
def smax2_of(B, theta):
    """largest singular value of Lambda B Lambda (any m)."""
    M = B.shape[0]
    lam = np.empty(M)
    lam[0] = 1.0
    for j in range(1, M):
        lam[j] = np.exp(0.5 * theta[j - 1])
    A = np.empty((M, M), dtype=np.complex128)
    for i in range(M):
        for j in range(M):
            A[i, j] = lam[i] * B[i, j] * lam[j]
    G = A @ A.conj().T
    ev = np.linalg.eigvalsh(G)
    return np.sqrt(max(ev[-1], 0.0))


@nb.njit(cache=True)
def ideal_moments(B, theta):
    """means (m,) and covariance (m,m) of the herald photon numbers of the damped normalized state."""
    M = B.shape[0]
    m = M - 1
    lam = np.empty(M)
    lam[0] = 1.0
    for j in range(1, M):
        lam[j] = np.exp(0.5 * theta[j - 1])
    A = np.empty((M, M), dtype=np.complex128)
    for i in range(M):
        for j in range(M):
            A[i, j] = lam[i] * B[i, j] * lam[j]
    I = np.eye(M).astype(np.complex128)
    R = np.linalg.inv(I - A.conj() @ A)
    Cm = R - I
    Mm = A @ R
    mean = np.empty(m)
    S = np.empty((m, m))
    for j in range(m):
        mean[j] = Cm[j + 1, j + 1].real
    for j in range(m):
        for k in range(m):
            v = abs(Mm[j + 1, k + 1]) ** 2 + abs(Cm[j + 1, k + 1]) ** 2
            if j == k:
                v += Cm[j + 1, j + 1].real
            S[j, k] = v
    return mean, S


# ----------------------------------------------------------------------------- m = 2

@nb.njit(cache=True)
def _box2(C, X, eta, K1, K2):
    """p^eta(l) for l < (K1, K2)."""
    T1 = _tmat(X[0], eta[0])
    T2 = _tmat(X[1], eta[1])
    P = np.zeros((3, 3))
    for i1 in range(3):
        for i2 in range(3):
            c = C[i1, i2]
            if c == 0.0:
                continue
            for l1 in range(3):
                for l2 in range(3):
                    P[l1, l2] += c * T1[i1, l1] * T2[i2, l2]
    FX = 0.0
    for i1 in range(3):
        for i2 in range(3):
            FX += C[i1, i2] * X[0] ** i1 * X[1] ** i2
    H = np.zeros((K1, K2))
    P00 = P[0, 0]
    H[0, 0] = P00 ** -0.5
    for d in range(1, K1 + K2 - 1):
        lo = d - (K2 - 1)
        if lo < 0:
            lo = 0
        hi = d if d < K1 - 1 else K1 - 1
        for k1 in range(lo, hi + 1):
            k2 = d - k1
            acc = 0.0
            for l1 in range(0, min(2, k1) + 1):
                for l2 in range(0, min(2, k2) + 1):
                    if l1 == 0 and l2 == 0:
                        continue
                    pl = P[l1, l2]
                    if pl != 0.0:
                        acc += (0.5 * (l1 + l2) - d) * pl * H[k1 - l1, k2 - l2]
            H[k1, k2] = acc / (P00 * d)
    if FX <= 0.0:
        return H * np.nan, FX
    return H * np.sqrt(FX), FX


@nb.njit(cache=True)
def _pois(delta, K):
    w = np.zeros(K)
    if delta == 0.0:
        w[0] = 1.0
        return w
    w[0] = np.exp(-delta)
    for d in range(1, K):
        w[d] = w[d - 1] * delta / d
    return w


@nb.njit(cache=True)
def lnp2(B, C, theta, n, eta, delta, cap):
    """ln p (registered pattern n) or -inf outside {smax < cap} (cap <= 1)."""
    s = smax2_of(B, theta)
    if not (s < cap) or not (s < 1.0):
        return -np.inf
    X = np.exp(theta)
    p, FX = _box2(C, X, eta, n[0] + 1, n[1] + 1)
    if delta[0] == 0.0 and delta[1] == 0.0:
        v = p[n[0], n[1]]
    else:
        w1 = _pois(delta[0], n[0] + 1)
        w2 = _pois(delta[1], n[1] + 1)
        v = 0.0
        for l1 in range(n[0] + 1):
            for l2 in range(n[1] + 1):
                v += w1[n[0] - l1] * w2[n[1] - l2] * p[l1, l2]
    if not (v > 0.0):
        return -np.inf
    return np.log(v)


@nb.njit(cache=True)
def full2(B, C, theta, n, eta, delta):
    """(ln p, grad, hess) inside Omega (no cap test)."""
    X = np.exp(theta)
    p, FX = _box2(C, X, eta, n[0] + 3, n[1] + 3)
    r1 = (1.0 - eta[0]) / eta[0]
    r2 = (1.0 - eta[1]) / eta[1]
    w1 = _pois(delta[0], n[0] + 1)
    w2 = _pois(delta[1], n[1] + 1)
    S0 = 0.0
    S1 = np.zeros(2)
    S2 = np.zeros((2, 2))
    for l1 in range(n[0] + 1):
        for l2 in range(n[1] + 1):
            w = w1[n[0] - l1] * w2[n[1] - l2]
            if w == 0.0:
                continue
            p00 = p[l1, l2]
            p10 = p[l1 + 1, l2]
            p01 = p[l1, l2 + 1]
            p20 = p[l1 + 2, l2]
            p02 = p[l1, l2 + 2]
            p11 = p[l1 + 1, l2 + 1]
            S0 += w * p00
            S1[0] += w * (l1 * p00 + (l1 + 1) * r1 * p10)
            S1[1] += w * (l2 * p00 + (l2 + 1) * r2 * p01)
            S2[0, 0] += w * (l1 * l1 * p00 + (l1 + 1) * (2 * l1 + 1) * r1 * p10 + (l1 + 1) * (l1 + 2) * r1 * r1 * p20)
            S2[1, 1] += w * (l2 * l2 * p00 + (l2 + 1) * (2 * l2 + 1) * r2 * p01 + (l2 + 1) * (l2 + 2) * r2 * r2 * p02)
            S2[0, 1] += w * (l1 * l2 * p00 + l1 * (l2 + 1) * r2 * p01 + (l1 + 1) * l2 * r1 * p10
                             + (l1 + 1) * (l2 + 1) * r1 * r2 * p11)
    S2[1, 0] = S2[0, 1]
    mean, Sig = ideal_moments(B, theta)
    Eq = S1 / S0
    Cq = S2 / S0 - np.outer(Eq, Eq)
    return np.log(S0), Eq - mean, Cq - Sig


@nb.njit(parallel=True, cache=True)
def grid_lnp2(B, C, TH, n, eta, delta, cap):
    N = TH.shape[0]
    out = np.empty(N)
    for i in nb.prange(N):
        out[i] = lnp2(B, C, TH[i], n, eta, delta, cap)
    return out


# ----------------------------------------------------------------------------- m = 3

@nb.njit(cache=True)
def _box3(C, X, eta, K1, K2, K3):
    T1 = _tmat(X[0], eta[0])
    T2 = _tmat(X[1], eta[1])
    T3 = _tmat(X[2], eta[2])
    P = np.zeros((3, 3, 3))
    for i1 in range(3):
        for i2 in range(3):
            for i3 in range(3):
                c = C[i1, i2, i3]
                if c == 0.0:
                    continue
                for l1 in range(3):
                    t1 = c * T1[i1, l1]
                    if t1 == 0.0:
                        continue
                    for l2 in range(3):
                        t2 = t1 * T2[i2, l2]
                        if t2 == 0.0:
                            continue
                        for l3 in range(3):
                            P[l1, l2, l3] += t2 * T3[i3, l3]
    FX = 0.0
    for i1 in range(3):
        for i2 in range(3):
            for i3 in range(3):
                FX += C[i1, i2, i3] * X[0] ** i1 * X[1] ** i2 * X[2] ** i3
    H = np.zeros((K1, K2, K3))
    P000 = P[0, 0, 0]
    H[0, 0, 0] = P000 ** -0.5
    # nonzero terms
    L = np.zeros((26, 3), dtype=np.int64)
    PV = np.zeros(26)
    cnt = 0
    for l1 in range(3):
        for l2 in range(3):
            for l3 in range(3):
                if l1 == 0 and l2 == 0 and l3 == 0:
                    continue
                if P[l1, l2, l3] != 0.0:
                    L[cnt, 0] = l1
                    L[cnt, 1] = l2
                    L[cnt, 2] = l3
                    PV[cnt] = P[l1, l2, l3]
                    cnt += 1
    for d in range(1, K1 + K2 + K3 - 2):
        for k1 in range(0, min(d, K1 - 1) + 1):
            for k2 in range(0, min(d - k1, K2 - 1) + 1):
                k3 = d - k1 - k2
                if k3 > K3 - 1:
                    continue
                acc = 0.0
                for t in range(cnt):
                    l1 = L[t, 0]
                    l2 = L[t, 1]
                    l3 = L[t, 2]
                    if l1 <= k1 and l2 <= k2 and l3 <= k3:
                        acc += (0.5 * (l1 + l2 + l3) - d) * PV[t] * H[k1 - l1, k2 - l2, k3 - l3]
                H[k1, k2, k3] = acc / (P000 * d)
    if FX <= 0.0:
        return H * np.nan, FX
    return H * np.sqrt(FX), FX


@nb.njit(cache=True)
def lnp3(B, C, theta, n, eta, delta, cap):
    s = smax2_of(B, theta)
    if not (s < cap) or not (s < 1.0):
        return -np.inf
    X = np.exp(theta)
    p, FX = _box3(C, X, eta, n[0] + 1, n[1] + 1, n[2] + 1)
    if delta[0] == 0.0 and delta[1] == 0.0 and delta[2] == 0.0:
        v = p[n[0], n[1], n[2]]
    else:
        w1 = _pois(delta[0], n[0] + 1)
        w2 = _pois(delta[1], n[1] + 1)
        w3 = _pois(delta[2], n[2] + 1)
        v = 0.0
        for l1 in range(n[0] + 1):
            for l2 in range(n[1] + 1):
                for l3 in range(n[2] + 1):
                    v += w1[n[0] - l1] * w2[n[1] - l2] * w3[n[2] - l3] * p[l1, l2, l3]
    if not (v > 0.0):
        return -np.inf
    return np.log(v)


@nb.njit(cache=True)
def full3(B, C, theta, n, eta, delta):
    X = np.exp(theta)
    p, FX = _box3(C, X, eta, n[0] + 3, n[1] + 3, n[2] + 3)
    r = np.empty(3)
    for j in range(3):
        r[j] = (1.0 - eta[j]) / eta[j]
    w1 = _pois(delta[0], n[0] + 1)
    w2 = _pois(delta[1], n[1] + 1)
    w3 = _pois(delta[2], n[2] + 1)
    S0 = 0.0
    S1 = np.zeros(3)
    S2 = np.zeros((3, 3))
    l = np.zeros(3, dtype=np.int64)
    for l1 in range(n[0] + 1):
        for l2 in range(n[1] + 1):
            for l3 in range(n[2] + 1):
                w = w1[n[0] - l1] * w2[n[1] - l2] * w3[n[2] - l3]
                if w == 0.0:
                    continue
                l[0] = l1
                l[1] = l2
                l[2] = l3
                p0 = p[l1, l2, l3]
                S0 += w * p0
                for j in range(3):
                    e = np.zeros(3, dtype=np.int64)
                    e[j] = 1
                    pj = p[l1 + e[0], l2 + e[1], l3 + e[2]]
                    pjj = p[l1 + 2 * e[0], l2 + 2 * e[1], l3 + 2 * e[2]]
                    lj = l[j]
                    S1[j] += w * (lj * p0 + (lj + 1) * r[j] * pj)
                    S2[j, j] += w * (lj * lj * p0 + (lj + 1) * (2 * lj + 1) * r[j] * pj + (lj + 1) * (lj + 2) * r[j] * r[j] * pjj)
                    for k in range(j + 1, 3):
                        f = np.zeros(3, dtype=np.int64)
                        f[k] = 1
                        pk = p[l1 + f[0], l2 + f[1], l3 + f[2]]
                        pjk = p[l1 + e[0] + f[0], l2 + e[1] + f[1], l3 + e[2] + f[2]]
                        lk = l[k]
                        S2[j, k] += w * (lj * lk * p0 + lj * (lk + 1) * r[k] * pk + (lj + 1) * lk * r[j] * pj
                                         + (lj + 1) * (lk + 1) * r[j] * r[k] * pjk)
    for j in range(3):
        for k in range(j + 1, 3):
            S2[k, j] = S2[j, k]
    mean, Sig = ideal_moments(B, theta)
    Eq = S1 / S0
    Cq = S2 / S0 - np.outer(Eq, Eq)
    return np.log(S0), Eq - mean, Cq - Sig


@nb.njit(parallel=True, cache=True)
def grid_lnp3(B, C, TH, n, eta, delta, cap):
    N = TH.shape[0]
    out = np.empty(N)
    for i in nb.prange(N):
        out[i] = lnp3(B, C, TH[i], n, eta, delta, cap)
    return out


# ----------------------------------------------------------------------------- python wrappers

def lnp(B, theta, n, eta=1.0, delta=0.0, cap=1.0):
    B = np.ascontiguousarray(B, dtype=np.complex128)
    m = B.shape[0] - 1
    C = fcoef(B)
    th = np.ascontiguousarray(theta, dtype=float)
    nn = np.ascontiguousarray(n, dtype=np.int64)
    et = np.broadcast_to(np.asarray(eta, float), (m,)).copy()
    de = np.broadcast_to(np.asarray(delta, float), (m,)).copy()
    if m == 2:
        return lnp2(B, C, th, nn, et, de, cap)
    if m == 3:
        return lnp3(B, C, th, nn, et, de, cap)
    raise ValueError("m must be 2 or 3")


def full(B, theta, n, eta=1.0, delta=0.0):
    B = np.ascontiguousarray(B, dtype=np.complex128)
    m = B.shape[0] - 1
    C = fcoef(B)
    th = np.ascontiguousarray(theta, dtype=float)
    nn = np.ascontiguousarray(n, dtype=np.int64)
    et = np.broadcast_to(np.asarray(eta, float), (m,)).copy()
    de = np.broadcast_to(np.asarray(delta, float), (m,)).copy()
    if m == 2:
        return full2(B, C, th, nn, et, de)
    if m == 3:
        return full3(B, C, th, nn, et, de)
    raise ValueError("m must be 2 or 3")


def grid_lnp(B, TH, n, eta=1.0, delta=0.0, cap=1.0):
    B = np.ascontiguousarray(B, dtype=np.complex128)
    m = B.shape[0] - 1
    C = fcoef(B)
    TH = np.ascontiguousarray(TH, dtype=float)
    nn = np.ascontiguousarray(n, dtype=np.int64)
    et = np.broadcast_to(np.asarray(eta, float), (m,)).copy()
    de = np.broadcast_to(np.asarray(delta, float), (m,)).copy()
    if m == 2:
        return grid_lnp2(B, C, TH, nn, et, de, cap)
    return grid_lnp3(B, C, TH, nn, et, de, cap)


def smax(B, theta):
    return smax2_of(np.ascontiguousarray(B, dtype=np.complex128), np.ascontiguousarray(theta, dtype=float))
