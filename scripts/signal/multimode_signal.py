"""Several signal modes (Suppl. Sec. S5), S = 2 and m = 2, with a vanishing signal-signal block: strict concavity of
ln p_S in theta, uniqueness and existence, checked numerically for 200 random sources and for the single-rail Bell-state
generator of Fiurasek, Quantum Sci. Technol. 11, 035074 (2026), Sec. 6: B = [[0,0,1,0],[0,0,0,1],[1,0,s1,w],[0,1,w,s2]]
(an example that the paper does not quote).  The last check, the removal of a nonzero signal-signal block without a
bound by a passive transformation of the signal modes and one squeezer per signal mode, belongs to a draft of Suppl.
Sec. S5; the arXiv version does not state it (there the block B_ss takes the place of s_0).  The other checks of
Suppl. Sec. S5 are in multisignal_checks.py, multisignal_scaling.py and multisignal_t5b.py.
Console output: logs/multimode_signal.log."""
import numpy as np
np.seterr(over="ignore", invalid="ignore")   # far-out trial points of the bisection overflow harmlessly (smax = inf)
rng = np.random.default_rng(3)
def damped(B, th, S):
    lam = np.concatenate((np.ones(S), np.exp(np.asarray(th) / 2)))
    return lam[:, None] * B * lam[None, :]
def moments(A, S):
    R = np.linalg.inv(np.eye(A.shape[0]) - A.conj() @ A)
    C = R - np.eye(A.shape[0]); M = A @ R
    cov = np.abs(M) ** 2 + np.abs(C) ** 2 + np.diag(np.real(np.diag(C)))
    return np.real(np.diag(C))[S:], cov[S:, S:]
def smax(A):
    if not np.all(np.isfinite(A)): return np.inf
    return np.linalg.svd(A, compute_uv=False)[0]
def lnp(B, th, n, S):
    A = damped(B, th, S)
    if smax(A) >= 1: return -np.inf
    return float(np.dot(n, th) + 0.5 * np.log(np.linalg.det(np.eye(A.shape[0]) - A @ A.conj().T).real))
def newton(B, n, S, th0):
    th = np.array(th0, float)
    for it in range(200):
        A = damped(B, th, S); mean, Sig = moments(A, S)
        g = n - mean; step = np.linalg.solve(Sig, g); dec = g @ step
        if dec / 2 < 1e-14: return th, it
        t = 1.0
        f0 = lnp(B, th, n, S)
        while lnp(B, th + t * step, n, S) < f0 + 1e-4 * t * (g @ step):
            t /= 2
            if t < 1e-14: return th, -1
        th = th + t * step
    return th, -2
worst_min_eig = np.inf
failures = 0
for trial in range(200):
    S = 2; m = 2
    s1, s2, w = (rng.normal(size=3) + 1j * rng.normal(size=3))
    B = np.zeros((4, 4), complex); B[0, 2] = B[2, 0] = 1; B[1, 3] = B[3, 1] = 1
    if trial % 2:   # generic signal-herald coupling
        B[0, 3] = B[3, 0] = rng.normal() + 1j * rng.normal(); B[1, 2] = B[2, 1] = rng.normal() + 1j * rng.normal()
    B[2, 2] = s1; B[3, 3] = s2; B[2, 3] = B[3, 2] = w
    n = rng.integers(1, 5, size=2).astype(float)
    # starts
    ends = []
    for k in range(6):
        g = rng.normal(size=2)
        lo, hi = -60.0, 20.0
        target = rng.uniform(0.1, 0.9)
        for _ in range(80):
            mid = (lo + hi) / 2
            if smax(damped(B, mid + g, S)) < target: lo = mid
            else: hi = mid
        th, it = newton(B, n, S, lo + g)
        ends.append((th, it, lnp(B, th, n, S)))
        A = damped(B, th, S); mean, Sig = moments(A, S)
        worst_min_eig = min(worst_min_eig, np.linalg.eigvalsh(Sig)[0])
    spread = max(np.linalg.norm(e[0] - ends[0][0]) for e in ends)
    if spread > 1e-6 or any(e[1] < 0 for e in ends):
        print("non-unique or failed", trial, spread, [e[1] for e in ends]); failures += 1
print(f"200 random sources with two signal and two heralding modes, 6 starting points each: {failures} sources with "
      f"starts that failed or ended more than 1e-6 apart; smallest covariance eigenvalue at the optima {worst_min_eig:.4f}")
# Bell-state example of Fiurasek, Quantum Sci. Technol. 11, 035074 (2026), Sec. 6, with s1 = s2 = 0, w = 0.5, pattern (1,1)
B = np.zeros((4, 4)); B[0, 2] = B[2, 0] = 1; B[1, 3] = B[3, 1] = 1; B[2, 3] = B[3, 2] = 0.5
th, it = newton(B, np.array([1.0, 1.0]), 2, [-2.0, -2.0]); print("Bell example optimum X =", np.exp(th), "iterations", it, "means", moments(damped(B, th, 2), 2)[0])
# Removal of the signal-signal block without a bound (a draft of Suppl. Sec. S5, not in the arXiv version): a passive transformation of the signal modes (Takagi
# factorization of the block) and one squeezer per signal mode, B'_ii = 0, B'_ik = B_ik cosh r (k != i),
# B'_jk = B_jk + B_ij B_ik conj(B_ii) cosh^2 r (j, k != i). The herald statistics depend only on the second moments of
# the heralding modes, <a_j^dag a_k> and <a_j a_k>, which are compared at random admissible damping.
def takagi(Ssym):
    W, sv, Vh = np.linalg.svd(Ssym)                   # Ssym = W diag(sv) Vh, and W = conj(V) D with D diagonal unitary
    D = Vh.conj() @ W                                 # for distinct singular values
    U = Vh.T @ np.diag(np.sqrt(np.diag(D)))
    assert np.allclose(U @ np.diag(sv) @ U.T, Ssym, atol=1e-12)
    return U, sv
def herald_moments(A, S):
    R = np.linalg.inv(np.eye(A.shape[0]) - A.conj() @ A)
    C = R - np.eye(A.shape[0]); M = A @ R
    return C[S:, S:], M[S:, S:]
worst = 0.0; same_domain = True; compared = 0
for trial in range(200):
    S, m = 2, 2
    B = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)); B = (B + B.T) / 2
    Bss = B[:S, :S]; B[:S, :S] = 0.9 * Bss / np.linalg.svd(Bss, compute_uv=False)[0] * rng.uniform(0.1, 1.0)
    U, sv = takagi(B[:S, :S])
    T = np.eye(4, dtype=complex); T[:S, :S] = U.conj().T
    Bp = T @ B @ T.T                                   # signal block becomes diag(sv)
    assert np.allclose(Bp[:S, :S], np.diag(sv), atol=1e-12)
    for i in range(S):
        b = Bp[i, i]; r = np.arctanh(abs(b)); ch = np.cosh(r)
        Bn = Bp.copy()
        for j in range(4):
            for k in range(4):
                if j != i and k != i:
                    Bn[j, k] = Bp[j, k] + Bp[i, j] * Bp[i, k] * np.conj(b) * ch ** 2
        for k in range(4):
            if k != i:
                Bn[i, k] = Bn[k, i] = Bp[i, k] * ch
        Bn[i, i] = 0.0
        Bp = Bn
    assert np.allclose(Bp[:S, :S], 0, atol=1e-12)
    for rep in range(5):
        th = rng.normal(size=m) - 3.0
        A, Ap = damped(B, th, S), damped(Bp, th, S)
        in1, in2 = smax(A) < 1, smax(Ap) < 1
        same_domain &= (in1 == in2)
        if in1 and in2:
            (C1, M1), (C2, M2) = herald_moments(A, S), herald_moments(Ap, S); compared += 1
            worst = max(worst, np.abs(C1 - C2).max() / (1 + np.abs(C1).max()), np.abs(M1 - M2).max() / (1 + np.abs(M1).max()))
print(f"signal-signal block removed for 200 random sources with two signal and two heralding modes: largest relative "
      f"difference of the heralding-mode moments at {compared} admissible damping points {worst:.1e}; "
      f"admissibility the same at all 1000 test points: {same_domain}")
