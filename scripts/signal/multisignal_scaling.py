"""Several signal modes (Suppl. Sec. S5): p_S^max for the patterns (n, n) with S = 2 signal and m = 2 heralding modes
keeps the scaling n^(-(m+1)/2) = n^(-3/2) of one signal mode (Sec. V A).

Three random complex sources with sigma_max(B_ss) = 0.3.  The optimum comes from Newton's method
(heralding_damping.multisignal), and p_S at the optimum from the generating function (S16) with K = diag(1, 1, X_1, X_2)
and the recursion (S17) with eta = 1.  It is checked against brute-force Fock amplitudes for n <= 2 and against
40-digit arithmetic at n = 128.  Console output: logs/multisignal_scaling.log."""
import itertools

import mpmath as mp
import numpy as np

from heralding_damping import multisignal

rng = np.random.default_rng(31)
S, m = 2, 2


def damp(B, th):
    return multisignal.damp(B, th, S)[0]


def moments(B, th):
    """(Phi, <n>, Sigma) of the heralding modes, or None outside Omega."""
    r = multisignal.moments(B, th, S)
    return None if r is None else r[:3]


def newton(B, n, th):
    th, it, ok = multisignal.newton(B, S, n, th, tol=1e-14, maxit=3000)
    if not ok:
        raise RuntimeError("Newton's method did not converge")
    return th


def pS_rec(B, th, n, dps=None):
    """p_S(theta) for the pattern n from Eqs. (S16), (S17) with eta = 1; dps: mpmath precision, None = double."""
    X = np.exp(np.asarray(th, float))
    if dps: mp.mp.dps = dps
    num = (lambda x: mp.mpf(x)) if dps else float
    Bm = mp.matrix(B.tolist()) if dps else B
    def detJ(Xv):
        if dps:
            Kd = mp.diag([1] * S + list(Xv)); D = S + m
            return mp.re(mp.det(mp.eye(D) - Bm * Kd * Bm.H * Kd))
        Kd = np.diag(np.r_[np.ones(S), Xv]); return np.linalg.det(np.eye(S + m) - B @ Kd @ B.conj().T @ Kd).real
    Xh = [mp.mpf(float(x)) for x in X] if dps else X
    # T(y) = detJ(X o y) has degree <= 2 in each y_j: fit its 3^m coefficients exactly on the grid {0,1/2,1}^m
    grid = list(itertools.product([0, 0.5, 1], repeat=m)); exps = list(itertools.product(range(3), repeat=m))
    if dps:
        V = mp.matrix([[mp.mpf(float(np.prod([y[i] ** e[i] for i in range(m)]))) for e in exps] for y in grid])
        R = mp.matrix([detJ([Xh[i] * mp.mpf(y[i]) for i in range(m)]) for y in grid])
        tv = mp.lu_solve(V, R); t = {e: tv[i] for i, e in enumerate(exps)}
    else:
        V = np.array([[np.prod([y[i] ** e[i] for i in range(m)]) for e in exps] for y in grid])
        R = np.array([detJ(X * np.array(y)) for y in grid]); t = dict(zip(exps, np.linalg.solve(V, R)))
    f = {}
    t0 = t[(0,) * m]
    for k in sorted(itertools.product(*[range(c + 1) for c in n]), key=sum):
        if sum(k) == 0: f[k] = t0 ** (-0.5) if not dps else 1 / mp.sqrt(t0); continue
        acc = 0
        for l, tl in t.items():
            if sum(l) == 0 or any(l[i] > k[i] for i in range(m)): continue
            acc += tl * (sum(k) - num(0.5) * sum(l)) * f[tuple(k[i] - l[i] for i in range(m))]
        f[k] = -acc / (t0 * sum(k))
    dj = detJ(Xh)
    return (mp.sqrt(dj) * f[tuple(n)]) if dps else np.sqrt(dj) * f[tuple(n)]


def pS_fock(B, th, n, K=40):
    """Brute force: Fock amplitudes of the damped source, signal modes truncated at K photons."""
    A = damp(B, th); D = S + m
    shape = (K + 1,) * S + tuple(c + 1 for c in n)
    c = np.zeros(shape, complex); c[(0,) * D] = 1
    idx = sorted(itertools.product(*[range(s) for s in shape]), key=sum)
    for k in idx[1:]:
        j = next(i for i in range(D) if k[i] > 0); km = list(k); km[j] -= 1
        v = 0
        for l in range(D):
            if km[l] > 0:
                kk = list(km); kk[l] -= 1; v += A[j, l] * np.sqrt(km[l]) * c[tuple(kk)]
        c[k] = v / np.sqrt(k[j])
    norm2 = np.sum(np.abs(c[(slice(None),) * S + tuple(n)]) ** 2)
    Phi = moments(B, th)[0]
    return norm2 * np.exp(-Phi)


print("S=2 signal modes, m=2 heralding modes, random complex B (sigma_max(B_ss)=0.3), patterns (n,n)")
for trial in range(3):
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)); B = (Z + Z.T) / 2
    B[:S, :S] *= 0.3 / np.linalg.svd(B[:S, :S], compute_uv=False).max()
    th = np.array([-3.0, -3.0])
    while moments(B, th) is None: th -= 0.5
    ns = [1, 2, 4, 8, 16, 32, 64, 128]; lp = []
    for nn in ns:
        th = newton(B, [nn, nn], th); p = pS_rec(B, th, (nn, nn)); lp.append(np.log(p))
        if nn <= 2:
            pf = pS_fock(B, th, (nn, nn), K=40)
            print(f"   trial {trial} n={nn}: p_S^max {p:.6e}, brute force {pf:.6e}, rel. diff {abs(p - pf) / p:.1e}")
    pm = pS_rec(B, th, (128, 128), dps=40)
    Phi, nb, Sig = moments(B, th)
    est = 0.5 * np.log((2 * np.pi) ** m * np.linalg.det(Sig))
    ex = -np.diff(lp) / np.diff(np.log(ns))
    smax = np.linalg.svd(damp(B, th), compute_uv=False).max()
    print(f"   trial {trial}: -ln p_S^max at n=1..128: {np.round(-np.array(lp), 3)}")
    print(f"      local exponents: {np.round(ex, 3)}; n=128: double vs 40 digits rel. diff {abs(float(pm) - np.exp(lp[-1])) / float(pm):.1e},"
          f" (1/p_S^max)/Gaussian estimate = {np.exp(-lp[-1] - est):.4f}, squeezing {10*np.log10((1+smax)/(1-smax)):.1f} dB")
