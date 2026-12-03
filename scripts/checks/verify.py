"""
Numerical verification of the identities and statements of the paper and its appendices.

The closed forms of heralding_damping.py are checked against brute-force Fock-space
construction of the (damped, possibly displaced) Gaussian state and against finite
differences.  Run with no arguments for all blocks, or name blocks, e.g.
    python scripts/checks/verify.py derivatives capped

Blocks
------
formulas     ln<G~|G~>, heralding probabilities and the invariance of the heralded state vs Fock space
moments      mean photon numbers and photon-number covariance, with displacement, vs Fock space
derivatives  grad ln p_S = n - <n>, hess ln p_S = -Sigma (with displacement) vs finite differences
support      <N, m|G~_B> = (N!/prod m_j!)^(1/2) for eq2_matrix sources (every pattern is possible)
concavity    Hessian of ln p_S at random feasible points of random eq2_matrix sources
convexity    midpoints of Omega and of Omega_mu in theta; Omega_mu(A0) = closure of Omega(A0/mu)
barrier      ln det(mu^2 I - A A^dag) is concave in theta, Hessian -2 Sigma of the source A0/mu
closedform   m = 1 quadratic (n+1)(1-s0^2) y^2 - (2n+1) y + n = 0
jacobi       X_j Tr[(I-BKB^dag K)^-1 (B P_j B^dag K + B K B^dag P_j)] = 2<n_j>, d ln p_S/d theta_j = Q_j/(2 det J)
boost        p_S(theta*)/p_S(0) = exp(KL(p_theta* || p_0)) for a physical reference generator
capped       barrier method vs SLSQP; KKT multiplier; d ln sigma_max / d theta_j = |U_j1|^2
existence    n_j = 0: p_S increases monotonically as theta_j -> -infinity
corank2      points where I - B K B^dag K has corank 2 solve Q_j = 0 for every pattern
multistart   many starts reach the same optimum
"""
from __future__ import annotations
import itertools, math, sys
import numpy as np
from scipy.optimize import minimize
from heralding_damping import (eq2_matrix, damped_matrix, sigma_max, admissible, takagi, log_norm,
                               mean_photon_numbers, photon_covariance, log_pS, gradient, hessian,
                               maximize, maximize_capped)

RNG = np.random.default_rng(20260916)


def random_eq2(m, rng=RNG, real=False):
    s = rng.normal(size=m) + (0 if real else 1j * rng.normal(size=m))
    nu = rng.normal(size=(m, m)) + (0 if real else 1j * rng.normal(size=(m, m)))
    return eq2_matrix(s / np.sqrt(2), nu / np.sqrt(2))


def random_feasible_theta(A0, rng=RNG, lo=0.05, hi=0.95):
    """theta = c 1 + g with g standard normal and sigma_max uniform on [lo, hi]."""
    m = A0.shape[0] - 1
    g = rng.normal(size=m)
    target = rng.uniform(lo, hi)
    a, b = -200.0, 200.0
    for _ in range(200):
        mid = 0.5 * (a + b)
        if admissible(A0, mid + g, cap=target):
            a = mid
        else:
            b = mid
    return a + g


# ------------------------------------------------- brute-force Fock machinery

from heralding_damping.fock import _adag, fock_amplitudes  # noqa: F401


def num_grad(f, x, h=1e-5):
    g = np.zeros_like(x)
    for i in range(len(x)):
        e = np.zeros_like(x); e[i] = h
        g[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g


def num_hess(f, x, h=1e-4):
    n = len(x); H = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            ei = np.zeros(n); ei[i] = h; ej = np.zeros(n); ej[j] = h
            v = [f(x + ei + ej), f(x + ei - ej), f(x - ei + ej), f(x - ei - ej)]
            if not all(np.isfinite(v)):
                return None
            H[i, j] = (v[0] - v[1] - v[2] + v[3]) / (4 * h * h)
    return H


def reference(m, rng=RNG, smax=0.4, real=False):
    """A physical reference generator: an eq2_matrix source damped to sigma_max = smax."""
    B = random_eq2(m, rng, real)
    a, b = -200.0, 200.0
    for _ in range(200):
        mid = 0.5 * (a + b)
        if admissible(B, np.full(m, mid), cap=smax):
            a = mid
        else:
            b = mid
    return damped_matrix(B, np.full(m, a))[0]


# -------------------------------------------------------------------- blocks

def b_formulas():
    print("[formulas] ln<G~|G~>, p_S and the heralded state against Fock-space construction")
    worst = 0.0
    for _ in range(4):
        A0 = reference(1, smax=0.45)
        b = 0.4 * (RNG.normal(size=2) + 1j * RNG.normal(size=2))
        v = fock_amplitudes(A0, b, (30, 30))
        worst = max(worst, abs(np.log(np.sum(np.abs(v) ** 2)) - log_norm(A0, b)))
    print(f"  max |ln<G~|G~> closed form - Fock|          = {worst:.1e}")
    A0 = reference(2, smax=0.5); n = np.array([2, 1]); cut = (40, 34, 34)
    def lp_fock(th):
        A, _ = damped_matrix(A0, th)
        v = fock_amplitudes(A, None, cut)
        return np.log(np.sum(np.abs(v[:, 2, 1]) ** 2) / np.sum(np.abs(v) ** 2))
    worst = 0.0
    for _ in range(4):
        th = RNG.normal(size=2) * 0.5
        if not admissible(A0, th, cap=0.6):
            continue
        worst = max(worst, abs((log_pS(A0, n, th) - log_pS(A0, n, np.zeros(2))) - (lp_fock(th) - lp_fock(np.zeros(2)))))
    print(f"  max |Delta ln p_S closed form - Fock|       = {worst:.1e}")
    def out(th):
        A, _ = damped_matrix(A0, th)
        a = fock_amplitudes(A, None, cut)[:, 2, 1]
        return a / np.linalg.norm(a)
    s0 = out(np.zeros(2)); worst = 1.0
    for _ in range(4):
        worst = min(worst, abs(np.vdot(s0, out(RNG.normal(size=2) * 0.8))))
    print(f"  min fidelity of the heralded state along the damping orbit = {worst:.12f}")


def b_moments():
    print("[moments] <n_j> and Cov(n_j, n_k), displaced and undisplaced, against Fock space")
    wm = wc = 0.0
    for trial in range(6):
        A = reference(2, smax=0.45)
        beta = 0.5 * (RNG.normal(size=3) + 1j * RNG.normal(size=3)) if trial % 2 else None
        cut = (36, 36, 36)
        P = np.abs(fock_amplitudes(A, beta, cut)) ** 2
        P /= P.sum()
        idx = np.indices(cut)
        mean = np.array([np.sum(idx[j] * P) for j in range(3)])
        cov = np.array([[np.sum(idx[j] * idx[k] * P) - mean[j] * mean[k] for k in range(3)] for j in range(3)])
        wm = max(wm, np.max(np.abs(mean - mean_photon_numbers(A, beta))))
        wc = max(wc, np.max(np.abs(cov - photon_covariance(A, beta))))
    print(f"  max |mean error| = {wm:.1e}    max |covariance error| = {wc:.1e}")


def b_derivatives():
    print("[derivatives] grad = n - <n>, hess = -Sigma (with and without displacement) vs finite differences")
    wg = wh = 0.0
    for trial in range(8):
        m = int(RNG.integers(1, 4)); A0 = reference(m, smax=RNG.uniform(0.2, 0.6))
        b = 0.6 * (RNG.normal(size=m + 1) + 1j * RNG.normal(size=m + 1)) if trial % 2 else None
        n = RNG.integers(1, 4, size=m).astype(float); th = RNG.normal(size=m) * 0.5
        if not admissible(A0, th, cap=0.9):
            continue
        f = lambda t: log_pS(A0, n, t, b)
        wg = max(wg, np.max(np.abs(gradient(A0, n, th, b) - num_grad(f, th))))
        H = num_hess(f, th)
        if H is not None:
            wh = max(wh, np.max(np.abs(H - hessian(A0, n, th, b))))
    print(f"  max |grad error| = {wg:.1e}    max |hess error| = {wh:.1e}")


def b_support():
    print("[support] <N, m|G~_B> = (N!/prod m_j!)^(1/2) with N = sum m_j, eq2_matrix sources")
    worst = 0.0
    for _ in range(10):
        B = random_eq2(2)
        v = fock_amplitudes(B, None, (6, 4, 4))
        for m1 in range(4):
            for m2 in range(4):
                N = m1 + m2
                if N < 6:
                    worst = max(worst, abs(v[N, m1, m2] - math.sqrt(math.factorial(N) / (math.factorial(m1) * math.factorial(m2)))))
    print(f"  max error = {worst:.1e}")


def b_concavity(ntrial=1500):
    print(f"[concavity] Hessian of ln p_S (finite differences) at {ntrial} random feasible points")
    worst = -np.inf; count = fails = 0
    for _ in range(ntrial):
        m = int(RNG.integers(1, 5)); B = random_eq2(m, real=RNG.random() < 0.3)
        b = ((RNG.normal(size=m + 1) + 1j * RNG.normal(size=m + 1)) * RNG.uniform(0, 1.2)
             if RNG.random() < 0.5 else None)
        n = RNG.integers(0, 8, size=m).astype(float)
        th = random_feasible_theta(B, lo=0.05, hi=0.97)
        f = lambda t: log_pS(B, n, t, b)
        H = num_hess(f, th, h=1e-4)
        if H is None:
            continue
        ev = np.linalg.eigvalsh((H + H.T) / 2)
        count += 1; worst = max(worst, ev.max() / max(1.0, abs(ev.min())))
        fails += ev.max() > 1e-5 * max(1.0, abs(ev.min()))
    print(f"  points {count}, largest relative Hessian eigenvalue {worst:.1e}, violations {fails}")


def b_convexity(ntrial=1500):
    print("[convexity] midpoints of Omega and Omega_mu in theta; Omega_mu(A0) = Omega(A0/mu)")
    bad = tot = badm = totm = mism = 0
    for _ in range(ntrial):
        m = int(RNG.integers(2, 5)); B = random_eq2(m, real=RNG.random() < 0.5)
        mu = RNG.uniform(0.3, 0.99)
        for _ in range(3):
            t1 = random_feasible_theta(B, lo=0.05, hi=0.999); t2 = random_feasible_theta(B, lo=0.05, hi=0.999)
            t = RNG.random()
            tot += 1; bad += not admissible(B, t * t1 + (1 - t) * t2)
            if admissible(B, t1, cap=mu) and admissible(B, t2, cap=mu):
                totm += 1; badm += sigma_max(damped_matrix(B, t * t1 + (1 - t) * t2)[0]) > mu * (1 + 1e-12)
            mism += admissible(B, t1, cap=mu) != admissible(B / mu, t1)
    print(f"  Omega: {tot} midpoints, {bad} outside;  Omega_mu: {totm} midpoints, {badm} outside;  "
          f"scaling identity mismatches {mism}")


def b_barrier(ntrial=200):
    print("[barrier] ln det(mu^2 I - A A^dag): Hessian in theta = -2 Sigma of A0/mu, negative definite")
    werr = 0.0; worst = -np.inf
    for _ in range(ntrial):
        m = int(RNG.integers(1, 5)); B = random_eq2(m); mu = RNG.uniform(0.3, 0.95)
        th = random_feasible_theta(B / mu, lo=0.05, hi=0.95)
        f = lambda t: (np.log(np.linalg.det(mu ** 2 * np.eye(m + 1) - damped_matrix(B, t)[0] @ damped_matrix(B, t)[0].conj().T).real)
                       if admissible(B / mu, t) else -np.inf)
        H = num_hess(f, th, h=1e-4)
        if H is None:
            continue
        Hc = -2 * photon_covariance(damped_matrix(B / mu, th)[0])[1:, 1:]
        werr = max(werr, np.max(np.abs(H - Hc)) / max(1.0, np.max(np.abs(Hc))))
        worst = max(worst, np.linalg.eigvalsh(Hc).max())
    print(f"  max relative Hessian error {werr:.1e}, largest eigenvalue {worst:.1e}")


def b_closedform():
    print("[closedform] m = 1:  (n+1)(1-s0^2) y^2 - (2n+1) y + n = 0,  y = X lambda^2")
    lam = 0.3
    for (n, s0) in [(1, 0.0), (3, 0.0), (5, 0.4), (8, 1.7), (12, 0.9), (20, 2.5), (50, 0.25)]:
        A0 = np.array([[0, lam], [lam, s0 * lam ** 2]], dtype=complex)
        a, bb, c = (n + 1) * (1 - s0 ** 2), -(2 * n + 1), n
        roots = ([-c / bb] if abs(a) < 1e-14 else
                 [(-bb - np.sqrt(bb * bb - 4 * a * c)) / (2 * a), (-bb + np.sqrt(bb * bb - 4 * a * c)) / (2 * a)])
        y = [r for r in roots if 0 < r < 1 / (1 + s0)][0]
        th, v, info = maximize(A0, [float(n)])
        print(f"  n={n:2d} s0={s0:4.2f}: y closed form {y:.12f}, Newton {np.exp(th[0]) * lam ** 2:.12f}")


def b_jacobi():
    print("[jacobi] trace form of Q_j of Fiurasek, Quantum Sci. Technol. 11, 035074 (2026) equals 2 det J (n_j - <n_j>); d ln p_S/d theta_j = Q_j/(2 det J)")
    w1 = w2 = 0.0
    for _ in range(10):
        m = int(RNG.integers(1, 5)); B = random_eq2(m, real=RNG.random() < 0.5)
        th = random_feasible_theta(B, lo=0.1, hi=0.9); X = np.exp(th)
        n = RNG.integers(1, 6, size=m).astype(float)
        K = np.diag(np.concatenate(([1.0], X)))
        W = np.eye(m + 1) - B @ K @ B.conj().T @ K
        Wi = np.linalg.inv(W)
        F = lambda XX: np.real(np.linalg.det(np.eye(m + 1) - B @ np.diag(np.concatenate(([1.0], XX))) @ B.conj().T @ np.diag(np.concatenate(([1.0], XX)))))
        means = mean_photon_numbers(damped_matrix(B, th)[0])[1:]
        for j in range(m):
            P = np.zeros((m + 1, m + 1)); P[j + 1, j + 1] = 1.0
            tr = X[j] * np.real(np.trace(Wi @ (B @ P @ B.conj().T @ K + B @ K @ B.conj().T @ P)))
            w1 = max(w1, abs(tr - 2 * means[j]))
            e = np.zeros(m); e[j] = 1e-6 * X[j]
            dF = (F(X + e) - F(X - e)) / (2e-6 * X[j])
            Q = 2 * n[j] * F(X) + X[j] * dF
            w2 = max(w2, abs(Q / (2 * F(X)) - gradient(B, n, th)[j]))
    print(f"  max |trace - 2<n_j>| = {w1:.1e}    max |Q_j/(2 det J) - (n_j - <n_j>)| = {w2:.1e}")


def b_boost():
    print("[boost] p_S(theta*)/p_S(0) = exp(KL(p_theta* || p_0)), physical reference generator, Fock space")
    for n in [(1, 1), (1, 2), (2, 2)]:
        A0 = reference(2, smax=0.4)
        th, v, info = maximize(A0, n)
        cut = (110, 70, 70)
        def herald(A):
            P = np.sum(np.abs(fock_amplitudes(A, None, cut)) ** 2, axis=0)
            return P / np.exp(log_norm(A))
        p0 = herald(A0); ps = herald(damped_matrix(A0, th)[0])
        mask = ps > 0
        kl = float(np.sum(ps[mask] * np.log(ps[mask] / p0[mask])))
        ratio = ps[n] / p0[n]
        print(f"  n={n}: ratio {ratio:.8e}, exp(KL) {np.exp(kl):.8e}, rel. difference {abs(ratio / np.exp(kl) - 1):.1e}"
              f"  (probability outside the Fock grid {1 - ps.sum():.0e})")


def b_capped():
    print("[capped] instance of Fig. 3, n = (3, 2), sigma_max capped at 90% of its unconstrained optimum")
    B = eq2_matrix([0.4, -0.3], {(0, 1): 0.6}).real
    n = np.array([3.0, 2.0])
    th, v, info = maximize(B, n)
    s_opt = sigma_max(damped_matrix(B, th)[0]); mu = 0.9 * s_opt
    thc, ic = maximize_capped(B, n, mu)
    A = damped_matrix(B, thc)[0]
    U, s = takagi(A)
    means = mean_photon_numbers(A)[1:]
    xi = (n - means) / np.abs(U[1:, 0]) ** 2
    r = minimize(lambda t: -log_pS(B, n, t), th - 1.0, method="SLSQP",
                 constraints=[{"type": "ineq", "fun": lambda t: np.log(mu) - np.log(sigma_max(damped_matrix(B, t)[0]))}],
                 options=dict(ftol=1e-15, maxiter=1000))
    print(f"  unconstrained sigma_max {s_opt:.4f}; capped at {mu:.4f}: means {np.round(means, 4)}, xi {np.round(xi, 4)},"
          f" singular values {np.round(s, 4)}, {ic['newton_iterations']} Newton steps in {ic['stages']} barrier stages")
    print(f"  barrier vs SLSQP: |theta difference| {np.max(np.abs(r.x - thc)):.1e}, ln p_S difference {log_pS(B, n, thc) - log_pS(B, n, r.x):+.1e}")
    worst = 0.0
    for _ in range(20):
        m = int(RNG.integers(1, 5)); B2 = random_eq2(m); th2 = random_feasible_theta(B2)
        U2, s2 = takagi(damped_matrix(B2, th2)[0])
        f = lambda t: np.log(sigma_max(damped_matrix(B2, t)[0]))
        worst = max(worst, np.max(np.abs(num_grad(f, th2, h=1e-6) - np.abs(U2[1:, 0]) ** 2)))
    print(f"  d ln sigma_max / d theta_j = |U_j1|^2: max error {worst:.1e}")
    # a real instance whose capped optimum has a degenerate sigma_1 (corner of Omega_mu)
    for pattern in [(1, 8), (8, 1), (6, 6)]:
        thc, ic = maximize_capped(B, np.array(pattern, float), mu)
        s = np.linalg.svd(damped_matrix(B, thc)[0], compute_uv=False)
        print(f"  pattern {pattern}: capped optimum singular values {np.round(s, 6)}")


def b_existence():
    print("[existence] n = (3, 0): p_S increases monotonically as theta_2 -> -infinity")
    B = eq2_matrix([0.4, -0.3], {(0, 1): 0.6}).real
    n = np.array([3.0, 0.0])
    ok = True; vals = []
    for t2 in np.linspace(-1.5, -30, 60):
        g = gradient(B, n, np.array([-1.0, t2]))
        ok &= g[1] < 0
        vals.append(log_pS(B, n, np.array([-1.0, t2])))
    print(f"  d ln p_S / d theta_2 < 0 along the line: {ok};  ln p_S increases: {bool(np.all(np.diff(vals) > 0))}")


def b_corank2():
    print("[corank2] points where I - B K B^dag K has corank 2 (complex X) solve Q_j = 0 for every pattern")
    rng = np.random.default_rng(11)
    m = 3; B = random_eq2(m, rng)
    def Wm(X):
        K = np.diag(np.concatenate(([1.0], X)))
        return np.eye(m + 1) - B @ K @ B.conj().T @ K
    def dW(X, j):
        K = np.diag(np.concatenate(([1.0], X))); E = np.zeros((m + 1, m + 1)); E[j + 1, j + 1] = 1.0
        return -(B @ E @ B.conj().T @ K + B @ K @ B.conj().T @ E)
    found = 0; worstQ = 0.0
    for _ in range(200):
        X = rng.normal(size=m) + 1j * rng.normal(size=m)
        for _ in range(60):
            U, s, Vh = np.linalg.svd(Wm(X)); U2, V2 = U[:, -2:], Vh.conj().T[:, -2:]
            S = U2.conj().T @ Wm(X) @ V2
            J = np.stack([(U2.conj().T @ dW(X, j) @ V2).ravel() for j in range(m)], axis=1)
            X = X + np.linalg.lstsq(J, -S.ravel(), rcond=None)[0]
            if not np.all(np.isfinite(X)) or np.max(np.abs(X)) > 1e4:
                break
        if not np.all(np.isfinite(X)) or np.max(np.abs(X)) > 1e4:
            continue
        s = np.linalg.svd(Wm(X), compute_uv=False)
        if s[-2] > 1e-10:
            continue
        found += 1
        F = np.linalg.det(Wm(X))
        for n in [(1, 1, 1), (3, 5, 2)]:
            for j in range(m):
                dF = np.trace(np.linalg.inv(Wm(X) + 1e-300 * np.eye(m + 1)) @ dW(X, j)) * F if abs(F) > 1e-300 else 0.0
                # use the adjugate form d det J = Tr(adj(J) dJ), adj(J) = 0 at corank 2
                Uw, sw, Vw = np.linalg.svd(Wm(X))
                adj = np.linalg.det(Uw) * np.linalg.det(Vw) * (Vw.conj().T @ np.diag([np.prod(np.delete(sw, i)) for i in range(m + 1)]) @ Uw.conj().T)
                Q = 2 * n[j] * F + X[j] * np.trace(adj @ dW(X, j))
                worstQ = max(worstQ, abs(Q))
    print(f"  corank-2 points found from 200 starts (with repetitions): {found}; max |Q_j| there = {worstQ:.1e}")


def b_multistart(ncase=100, nstart=10):
    print(f"[multistart] {ncase} random eq2_matrix instances x {nstart} random starts")
    nfail = 0; spread = 0.0
    for _ in range(ncase):
        m = int(RNG.integers(2, 7)); B = random_eq2(m, real=RNG.random() < 0.3)
        n = RNG.integers(1, 10, size=m)
        sols = []
        for _ in range(nstart):
            th, v, info = maximize(B, n, theta0=random_feasible_theta(B, lo=0.01, hi=0.999))
            if info["converged"]:
                sols.append(th)
        sols = np.array(sols)
        spread = max(spread, float(np.max(np.ptp(sols, axis=0))))
        nfail += len(sols) < nstart
    print(f"  instances with a non-converged start: {nfail};  largest spread of theta* over starts: {spread:.1e}")


BLOCKS = {"formulas": b_formulas, "moments": b_moments, "derivatives": b_derivatives, "support": b_support,
          "concavity": b_concavity, "convexity": b_convexity, "barrier": b_barrier, "closedform": b_closedform,
          "jacobi": b_jacobi, "boost": b_boost, "capped": b_capped, "existence": b_existence,
          "corank2": b_corank2, "multistart": b_multistart}

if __name__ == "__main__":
    names = sys.argv[1:] or list(BLOCKS)
    for name in names:
        BLOCKS[name]()
        print()
