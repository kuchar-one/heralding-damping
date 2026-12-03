"""Check of the 24 two-mode configurations of Fiurasek, Quantum Sci. Technol. 11, 035074 (2026), Table 1: Newton's
method reproduces the printed optimal damping parameters X_j (four decimals) and heralding probabilities p_S (six
decimals).  The comparison is made at the printed precision: a row agrees if |X_j - X_j(printed)| <= 1.5e-4 and
|p_S - p_S(printed)| <= 1.5e-6, that is, within one and a half units of the last printed digit.  (The printed p_S of
the configurations with small p_S have only two significant digits, so a relative tolerance is not appropriate.)"""
import sys, numpy as np, math

from heralding_damping import eq2_matrix, maximize, damped_matrix, sigma_max
from heralding_damping.capped_tools import dB_from_sigma
from heralding_damping.qst_configs import ROWS

def coeffs_exp_quadratic(A, degs):
    """Taylor coefficients c[k0,k1,k2] of exp(1/2 z^T A z) up to degrees degs (3 variables)."""
    d0, d1, d2 = degs
    shape = (d0 + 1, d1 + 1, d2 + 1)
    Q = np.zeros(shape, complex)  # the quadratic form 1/2 z^T A z as polynomial
    idx = [(2,0,0),(0,2,0),(0,0,2),(1,1,0),(1,0,1),(0,1,1)]
    for (a,b,c) in idx:
        if a <= d0 and b <= d1 and c <= d2:
            if (a,b,c) == (2,0,0): v = A[0,0]/2
            elif (a,b,c) == (0,2,0): v = A[1,1]/2
            elif (a,b,c) == (0,0,2): v = A[2,2]/2
            elif (a,b,c) == (1,1,0): v = A[0,1]
            elif (a,b,c) == (1,0,1): v = A[0,2]
            else: v = A[1,2]
            Q[a,b,c] += v
    def mul(P, R):
        out = np.zeros(shape, complex)
        nz = np.argwhere(np.abs(R) > 0)
        for (a,b,c) in nz:
            out[a:, b:, c:] += R[a,b,c] * P[:d0+1-a, :d1+1-b, :d2+1-c]
        return out
    E = np.zeros(shape, complex); E[0,0,0] = 1
    term = E.copy()
    total = E.copy()
    for j in range(1, (d0 + d1 + d2)//2 + 2):
        term = mul(term, Q) / j
        total += term
    return total

def pS_abs(B, X, n):
    theta = np.log(X)
    A, _ = damped_matrix(B, theta)
    N = sum(n)
    C = coeffs_exp_quadratic(A, (N, n[0], n[1]))
    amp2 = sum(abs(C[k0, n[0], n[1]])**2 * math.factorial(k0) * math.factorial(n[0]) * math.factorial(n[1]) for k0 in range(N+1))
    detv = np.linalg.det(np.eye(3) - A @ A.conj().T).real
    return math.sqrt(detv) * amp2, A

bad = 0
for i, (n1, n2, nu, s1, s2, X1, X2, pS) in enumerate(ROWS):
    B = eq2_matrix([s1, s2], {(0,1): nu})
    n = np.array([n1, n2], float)
    th, val, info = maximize(B, n)
    Xs = np.exp(th)
    p, A = pS_abs(B, Xs, (n1, n2))
    ptab, _ = pS_abs(B, np.array([X1, X2]), (n1, n2))
    sm = sigma_max(A)
    ok = np.all(np.abs(Xs - [X1, X2]) <= 1.5e-4) and abs(p - pS) <= 1.5e-6
    bad += (not ok)
    print(f"{i+1:2d} ({n1},{n2}) X*={Xs[0]:.4f},{Xs[1]:.4f} tab={X1:.4f},{X2:.4f}  pS*={p:.6f} tab={pS:.6f} pS(tabX)={ptab:.6f} sig={sm:.4f} dB={dB_from_sigma(sm):.2f} {'OK' if ok else 'MISMATCH'}")
print(f"rows that disagree at the printed precision: {bad} of {len(ROWS)}")
