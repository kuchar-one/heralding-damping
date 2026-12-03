"""Several signal modes (Suppl. Sec. S5): the moments, Newton's method and the herald statistics with lossy detectors
for S signal modes and m heralding modes, used by the scripts in scripts/signal/.

The signal modes are 0, ..., S-1 and the heralding modes S, ..., S+m-1.  The source is Eq. (1) with a complex symmetric
(S+m) x (S+m) matrix A = Lam B Lam and the displacement beta = Lam b, where Lam = diag(1, ..., 1, e^{theta_1/2}, ...,
e^{theta_m/2}) has S ones, so damping leaves the signal-signal block B_ss of B unchanged.  For one signal mode the
functions of heralding_damping.core are the reference."""
import itertools

import numpy as np


def damp(B, th, S):
    """The damped matrix A = Lam B Lam and the diagonal of Lam."""
    lam = np.r_[np.ones(S), np.exp(np.asarray(th) / 2)]
    return lam[:, None] * B * lam[None, :], lam


def moments(B, th, S, b=None):
    """(Phi, <n>, Sigma, sigma_max(A)) at theta, or None if sigma_max(A) >= 1 (theta outside Omega).

    Phi = ln <G~|G~> of the damped source (with the displacement Lam b if b is given), <n> and Sigma are the mean photon
    numbers and the photon-number covariance of the heralding modes, the gradient n - <n> and minus the Hessian of
    ln p_S."""
    A, lam = damp(B, th, S)
    D = A.shape[0]
    I = np.eye(D)
    s = np.linalg.svd(A, compute_uv=False)
    if s.max() >= 1:
        return None
    G = np.linalg.inv(I - A.conj().T @ A)
    C = G - I
    M = A @ G
    Phi = -0.5 * np.log(np.linalg.det(I - A @ A.conj().T).real)
    nb = np.diag(C).real.copy()
    Sig = np.abs(M) ** 2 + np.abs(C) ** 2 + np.diag(np.diag(C).real)
    if b is not None:
        beta = lam * b
        H = np.linalg.inv(I - A @ A.conj().T)
        al = H @ (beta + A @ beta.conj())
        Phi += (beta.conj() @ H @ (beta + A @ beta.conj())).real
        nb += np.abs(al) ** 2
        Sig = Sig + np.diag(np.abs(al) ** 2) + 2 * (np.outer(al, al.conj()) * C + np.outer(al.conj(), al.conj()) * M).real
    h = slice(S, D)
    return Phi, nb[h], Sig[h, h], s.max()


def newton(B, S, n, th0, b=None, tol=1e-12, maxit=500):
    """Newton's method with backtracking for the maximum of ln p_S over theta (ideal detection, pattern n).

    Returns (theta, iterations, converged); converged means lambda^2/2 < tol for the Newton decrement lambda, and a line
    search that accepts no step length ends the run without convergence."""
    th = np.array(th0, float)
    n = np.asarray(n, float)
    for it in range(maxit):
        Phi, nb, Sig, _ = moments(B, th, S, b)
        g = n - nb
        d = np.linalg.solve(Sig, g)
        lam2 = g @ d
        if lam2 / 2 < tol:
            return th, it, True
        f0 = n @ th - Phi
        t = min(1.0, 10 / np.abs(d).max())
        while True:
            r = moments(B, th + t * d, S, b)
            if r is not None and n @ (th + t * d) - r[0] >= f0 + 1e-4 * t * lam2:
                break
            t /= 2
            if t < 1e-14:
                return th, it, False
        th = th + t * d
    return th, maxit, False


def admissible_start(B, S, m):
    """Equal damping theta_j = t, lowered in steps of 0.25 from 0 until sigma_max(A) <= 0.5."""
    t = 0.0
    while moments(B, np.full(m, t), S) is None or moments(B, np.full(m, t), S)[3] > 0.5:
        t -= 0.25
    return np.full(m, t)


def rand_B(rng, S, m, adj=None, real=False, ss=0.3):
    """Random symmetric B with independent standard Gaussian entries (complex unless real), multiplied entrywise by the
    adjacency matrix adj if given.  The signal-signal block is rescaled to sigma_max(B_ss) = ss (< 1, so that damping
    can reach admissible sources)."""
    D = S + m
    Z = rng.normal(size=(D, D)) + (0 if real else 1j * rng.normal(size=(D, D)))
    B = (Z + Z.T) / 2
    if adj is not None:
        B = B * adj
    sv = np.linalg.svd(B[:S, :S], compute_uv=False).max()
    if sv > 0:
        B[:S, :S] *= ss / sv
    return B


def fock(A, beta, K):
    """Fock amplitudes c_k of exp(1/2 a^dag A a^dag + beta . a^dag)|0>, every mode truncated at K photons, as a
    dictionary k -> c_k, from the recursion sqrt(k_j) c_k = beta_j c_{k-e_j} + sum_l A_jl sqrt(k_l - delta_jl) c_{k-e_j-e_l}."""
    D = A.shape[0]
    c = {(0,) * D: 1.0 + 0j}
    keys = sorted(itertools.product(range(K + 1), repeat=D), key=sum)
    for k in keys[1:]:
        j = next(i for i in range(D) if k[i] > 0)
        km = list(k)
        km[j] -= 1
        val = beta[j] * c[tuple(km)]
        for l in range(D):
            if km[l] > 0:
                kk = list(km)
                kk[l] -= 1
                val += A[j, l] * np.sqrt(km[l]) * c[tuple(kk)]
        c[k] = val / np.sqrt(k[j])
    return c


def lossy_p(B, th, S, n, eta):
    """Probability that detectors of efficiency eta (no dark counts) register the pattern n, for the source damped by
    theta, from the generating function (S16) with K = diag(1, ..., 1, X_1, ..., X_m) and the recursion (S17).

    T(y) = det J(X o (1 - eta + eta y)) has degree <= 2 in every y_j; its 3^m coefficients are fitted exactly on the grid
    {0, 1/2, 1}^m."""
    m_ = B.shape[0] - S
    X = np.exp(np.asarray(th, float))

    def detJ(Xv):
        Kd = np.diag(np.r_[np.ones(S), Xv])
        return np.linalg.det(np.eye(S + m_) - B @ Kd @ B.conj().T @ Kd)

    pts = list(itertools.product([0.0, 0.5, 1.0], repeat=m_))
    V = np.array([[np.prod([y[i] ** e[i] for i in range(m_)]) for e in itertools.product(range(3), repeat=m_)] for y in pts])
    R = np.array([detJ(X * (1 - eta + eta * np.array(y))) for y in pts])
    t = dict(zip(itertools.product(range(3), repeat=m_), np.linalg.solve(V, R)))
    f = {}
    for k in sorted(itertools.product(*[range(nn + 1) for nn in n]), key=sum):
        if sum(k) == 0:
            f[k] = t[(0,) * m_] ** -0.5
            continue
        acc = 0
        for l, tl in t.items():
            if sum(l) == 0 or any(l[i] > k[i] for i in range(m_)):
                continue
            acc += tl * (sum(k) - 0.5 * sum(l)) * f[tuple(k[i] - l[i] for i in range(m_))]
        f[k] = -acc / (t[(0,) * m_] * sum(k))
    return (detJ(X) ** 0.5 * f[tuple(n)]).real
