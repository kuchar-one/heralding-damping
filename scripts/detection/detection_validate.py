"""60-digit reference for the herald statistics with loss and dark counts (binomial series of (1+Q)^(-1/2) in mpmath),
and a comparison with herald_statistics.lnp at far, intermediate and near-boundary points (Supplemental Material, Sec. S4)."""
import numpy as np, mpmath as mp, itertools, math, time
from heralding_damping.herald_statistics import *
from heralding_damping import log_pS
mp.mp.dps = 60
def lnp_mp(B, theta, n, eta, delta):
    """High-precision reference: binomial series of (1+Q)^(-1/2) in mpmath."""
    m = len(theta); X = [mp.e ** mp.mpf(t) for t in theta]
    Bm = mp.matrix(B.tolist())
    def F(Y):
        K = mp.diag([1] + list(Y))
        return mp.re(mp.det(mp.eye(m + 1) - Bm * K * Bm.transpose_conj() * K))
    # polynomial coefficients of P(t) by evaluating at t in {-1,0,1}^m (exact in high precision)
    nodes = [-1, 0, 1]; T = mp.matrix([[0, 1, 0], [-0.5, 0, 0.5], [0.5, -1, 0.5]])
    vals = {}
    for idx in itertools.product(range(3), repeat=m):
        t = [nodes[i] for i in idx]
        vals[idx] = F([X[j] * (1 - eta + eta * t[j]) for j in range(m)])
    import numpy as _np
    C = {}
    for idx in itertools.product(range(3), repeat=m):
        s = mp.mpf(0)
        for jdx in itertools.product(range(3), repeat=m):
            w = mp.mpf(1)
            for a in range(m):
                w *= T[idx[a], jdx[a]]
            s += w * vals[jdx]
        C[idx] = s
    shape = tuple(k + 1 for k in n)
    P0 = C[(0,) * m]
    Q = {k: C[k] / P0 for k in C if k != (0,) * m}
    # series of (1+Q)^(-1/2) truncated
    res = {tuple([0] * m): mp.mpf(1)}; term = {tuple([0] * m): mp.mpf(1)}; coef = mp.mpf(1)
    for j in range(1, sum(n) + 1):
        new = {}
        for a, va in term.items():
            for b, vb in Q.items():
                c = tuple(a[i] + b[i] for i in range(m))
                if all(c[i] <= n[i] for i in range(m)):
                    new[c] = new.get(c, 0) + va * vb
        term = new; coef *= (mp.mpf(-0.5) - (j - 1)) / j
        for c, v in term.items():
            res[c] = res.get(c, 0) + coef * v
    FX = F(X)
    arr = {k: mp.sqrt(FX / P0) * v for k, v in res.items()}
    if delta > 0:
        tot = mp.mpf(0)
        for j in itertools.product(*[range(k + 1) for k in n]):
            w = mp.mpf(1)
            for i in range(m):
                d = n[i] - j[i]; w *= mp.e ** (-delta) * mp.mpf(delta) ** d / mp.factorial(d)
            tot += w * arr.get(j, 0)
        return float(mp.log(tot))
    return float(mp.log(arr[tuple(n)]))
if __name__ == "__main__":
    rng = np.random.default_rng(1)
    worst = 0
    for trial in range(12):
        m = int(rng.choice([1, 2, 3]))
        s = (rng.normal(size=m) + 1j * rng.normal(size=m)); nu = rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))
        B = eq2_matrix(s, nu)
        n = tuple(int(v) for v in rng.integers(1, 6 if m < 3 else 4, size=m))
        eta = float(rng.choice([0.2, 0.7, 1.0])); delta = float(rng.choice([0, 0.01, 0.3]))
        # points: far damped, middle, near boundary
        c0 = -40.0; c1 = 10.0; g = rng.normal(size=m)
        for _ in range(80):
            mid = 0.5 * (c0 + c1)
            if admissible(B, mid + g): c0 = mid
            else: c1 = mid
        for th in (c0 + g - 25.0, c0 + g - 2.0, c0 + g - 1e-4):
            a = lnp(B, th, n, eta, delta); b = lnp_mp(B, th, n, eta, delta)
            worst = max(worst, abs(a - b) / max(1, abs(b)))
            print(m, n, eta, delta, np.round(th, 3), a, b, abs(a - b))
    print("worst relative error", worst)
