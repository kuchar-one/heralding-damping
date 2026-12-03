"""Several signal modes (Suppl. Sec. S5): numerical checks that the results for one signal mode carry over (Table S3).

Signal modes 0, ..., S-1 and heralding modes S, ..., S+m-1; A = Lam B Lam with Lam = diag(1, ..., 1, e^{theta/2}) and
beta = Lam b (heralding_damping.multisignal).  Checks:
T1  mean photon numbers, covariance and ln<G~|G~> of the heralding modes against brute-force Fock space, and the
    exponential tilting of the herald statistics (S = 2, m = 2, with and without displacement);
T2  Sigma > 0 under connectivity (Theorem 1), singular for a decoupled two-mode squeezed pair;
T3  W_k > 0 for sources in which every heralding mode is coupled directly to some signal mode, a unique optimum
    (Newton's method from 30 starts) for S in {2, 3} and m in {2, 3, 5} (Corollary 1), and an example without direct
    coupling, where the iterates diverge (Suppl. Sec. S6);
T4  squeezing bound: sigma_max(A) >= sigma_max(B_ss) and sigma_max(A) -> sigma_max(B_ss) as theta -> -inf,
    ln sigma_max convex along random lines (Prop. 2), and the leading singular vector has weight on the heralding modes
    at an active bound sigma_max(A) = mu > sigma_max(B_ss) (Prop. 7);
    T4b the example of Suppl. Sec. S5 in which sigma_max(A) = sigma_max(B_ss) = 0.5 for all X_1 <= 0.1;
T5  imperfect detection: at most one maximum for one heralding mode under loss (Theorem 2), and a negative definite
    Hessian of ln p_S between the ideal-detection optimum and the optimum for the pattern n/eta for nearly ideal
    detectors (Prop. 5; multisignal_t5b.py locates the lossy optimum itself);
T6  local exponents of the Gaussian estimate of p_S^max for the patterns (n, n), S = 2, m = 2 (multisignal_scaling.py
    computes p_S^max itself).
Console output: logs/multisignal_checks.log."""
import numpy as np

from heralding_damping.multisignal import damp, moments, newton, admissible_start, rand_B, fock, lossy_p

rng = np.random.default_rng(2026)

print("T1  mean photon numbers and covariance of the heralding modes vs Fock space, and tilting, S=2, m=2")
S, m = 2, 2
for trial in range(4):
    B = rand_B(rng, S, m); B = 0.45 * B / np.linalg.svd(B, compute_uv=False).max()
    b = (rng.normal(size=S + m) + 1j * rng.normal(size=S + m)) * 0.3 if trial % 2 else None
    K = 14
    def stats(th):
        A, lam = damp(B, th, S); beta = lam * (b if b is not None else np.zeros(S + m))
        c = fock(A, beta, K)
        P = {}
        for k, v in c.items(): P[k[S:]] = P.get(k[S:], 0) + abs(v) ** 2
        Z = sum(P.values()); ks = np.array(list(P)); p = np.array(list(P.values())) / Z
        mean = p @ ks; cov = (ks - mean).T @ ((ks - mean) * p[:, None])
        return P, Z, mean, cov
    th = np.array([-0.4, -0.7]); th2 = th + np.array([-0.3, 0.2])
    P, Z, mean, cov = stats(th); P2, Z2, _, _ = stats(th2)
    Phi, nb, Sig, sm = moments(B, th, S, b)
    tilt = max(abs(np.log(P2[k] / P[k]) - np.dot(k, th2 - th)) for k in [(0, 0), (1, 0), (2, 1), (3, 3), (1, 4)])
    tilt0 = np.log(P2[(0,0)] / P[(0,0)])
    print(f"   trial {trial} disp={b is not None} smax={sm:.2f}: |<n> - formula| = {np.abs(mean - nb).max():.1e},"
          f" |Cov - Sigma| = {np.abs(cov - Sig).max():.1e}, |ln Z - Phi| = {abs(np.log(Z) - Phi):.1e},"
          f" tilting: spread of ln(p'/p) - k.dtheta over patterns {tilt - abs(tilt0):.1e}")

print("T2  Sigma > 0 under connectivity, S=2: smallest eigenvalue of Sigma at random admissible theta")
graphs = {
  "each herald coupled to one signal mode (0-2, 1-3)": [(0,2),(1,3)],
  "chain 0-2-3-4, signal 1 coupled to 4": [(0,2),(2,3),(3,4),(1,4)],
  "heralds 2,3 coupled only to signal 1": [(1,2),(1,3)],
  "pure set 3-4 with single-mode squeezing (0-2, 1-2, 3-4)": [(0,2),(1,2),(3,4)],
  "pure set 3-4 without single-mode squeezing (TMSV)": [(0,2),(1,2),(3,4)],
}
for name, edges in graphs.items():
    m_ = 3 if max(max(e) for e in edges) >= 4 else 2; D = S + m_
    adj = np.eye(D)
    for i, j in edges: adj[i, j] = adj[j, i] = 1
    adj[0, 1] = adj[1, 0] = 1                                   # signal-signal coupling allowed
    worst = np.inf
    for _ in range(200):
        B = rand_B(rng, S, m_, adj)
        if "TMSV" in name: B[3, 3] = B[4, 4] = 0
        th = rng.uniform(-4, 0, size=m_)
        r = moments(B, th, S)
        if r is None: continue
        ev = np.linalg.eigvalsh(r[2]); worst = min(worst, ev[0] / ev[-1])
    print(f"   {name}: min over samples of lambda_min/lambda_max = {worst:.1e}")

print("T3a W_k > 0 for directly coupled sources (each herald coupled to some signal mode), S=2, m=2, k <= (4,4)")
for trial in range(3):
    adj = np.ones((4, 4)); adj[2, 0] = adj[0, 2] = 0; adj[3, 1] = adj[1, 3] = 0   # herald 2 only via signal 1, herald 3 only via signal 0
    if trial == 2: adj[2, 3] = adj[3, 2] = 0
    B = rand_B(rng, 2, 2, adj); A, lam = damp(B, [-2.0, -2.0], 2)
    c = fock(A, np.zeros(4), 8)
    W = {(k1, k2): sum(abs(v) ** 2 for k, v in c.items() if k[2:] == (k1, k2)) for k1 in range(5) for k2 in range(5)}
    print(f"   trial {trial}: min W_k over k <= (4,4) = {min(W.values()):.2e}")

print("T3b uniqueness: Newton from 30 random admissible starts, S in {2,3}, m in {2,3,5}, random complex B, n_j in 1..5")
for S_ in (2, 3):
    for m_ in (2, 3, 5):
        spreads = []; conv = 0; tot = 0
        for inst in range(10):
            B = rand_B(rng, S_, m_); n = rng.integers(1, 6, size=m_)
            ends = []
            for start in range(30):
                th0 = admissible_start(B, S_, m_) + rng.uniform(-3, 0.5, size=m_)
                while moments(B, th0, S_) is None: th0 -= 0.5
                th, it, ok = newton(B, S_, n, th0); tot += 1; conv += ok
                if ok: ends.append(th)
            ends = np.array(ends); spreads.append(np.abs(ends - ends[0]).max())
        print(f"   S={S_} m={m_}: converged {conv}/{tot}, largest spread of the end points {max(spreads):.1e}")

print("T3c without direct coupling: S=2, chain signal0-2-3, signal1-4 (m=3), pattern (2,2,1) on the face k2=k3")
adj = np.eye(5); adj[0,1]=adj[1,0]=1
for i, j in ((0,2),(2,3),(1,4)): adj[i,j]=adj[j,i]=1
adj[3,3] = 0; adj[2,2] = 1
B = rand_B(rng, 2, 3, adj, real=True); B[3,3] = 0
th, it, ok = newton(B, 2, [2, 2, 1], admissible_start(B, 2, 3), maxit=60)
r = moments(B, th, 2)
print(f"   converged={ok} after {it} steps, theta = {np.round(th,2)}, |A_23| = {abs(damp(B, th, 2)[0][2,3]):.1e}, <n> = {np.round(r[1],4)}")

print("T4  bound: sigma_max(A) >= sigma_max(B_ss) and -> it as theta -> -inf; ln sigma_max convex along random lines")
for trial in range(5):
    S_, m_ = 2, 3
    B = rand_B(rng, S_, m_, ss=rng.uniform(0.1, 0.6))
    sss = np.linalg.svd(B[:S_, :S_], compute_uv=False).max()
    lows = [np.linalg.svd(damp(B, np.full(m_, t), S_)[0], compute_uv=False).max() for t in (-5, -10, -20, -40)]
    th1, th2 = rng.uniform(-6, 2, size=m_), rng.uniform(-6, 2, size=m_)
    u = np.linspace(0, 1, 201); f = np.array([np.log(np.linalg.svd(damp(B, th1 + x * (th2 - th1), S_)[0], compute_uv=False).max()) for x in u])
    conv = (f[:-2] + f[2:] - 2 * f[1:-1]).min()
    print(f"   trial {trial}: sigma_max(B_ss)={sss:.4f}, sigma_max(A) at theta=-5..-40: {np.round(lows,4)}, min second difference of ln smax {conv:.1e}")
# heralding weight of the leading Takagi vector on the boundary sigma_max = mu > sigma_max(B_ss)
worst = 1
for trial in range(300):
    B = rand_B(rng, 2, 3, ss=rng.uniform(0.1, 0.6)); sss = np.linalg.svd(B[:2, :2], compute_uv=False).max()
    mu = min(0.99, sss + rng.uniform(0.01, 0.3))
    if mu <= sss: continue
    d = rng.normal(size=3); lo, hi = -40, 10
    if np.linalg.svd(damp(B, hi * d / np.abs(d).max(), 2)[0], compute_uv=False).max() < mu: continue
    for _ in range(80):
        mid = (lo + hi) / 2
        if np.linalg.svd(damp(B, mid * d / np.abs(d).max(), 2)[0], compute_uv=False).max() < mu: lo = mid
        else: hi = mid
    A = damp(B, lo * d / np.abs(d).max(), 2)[0]
    U, s, Vh = np.linalg.svd(A)
    worst = min(worst, np.sum(np.abs(U[2:, 0]) ** 2))
print(f"   smallest heralding weight of the leading singular vector on sigma_max = mu > sigma_max(B_ss): {worst:.2e}")

print("T4b example of Suppl. Sec. S5: B_ss with diagonal entries 0.3 and off-diagonal entry 0.2, one heralding mode with"
      " B_{0_1,1} = 1, B_{0_2,1} = -1, B_11 = 0")
B = np.array([[0.3, 0.2, 1.0], [0.2, 0.3, -1.0], [1.0, -1.0, 0.0]])
w = np.array([1.0, 1.0]) / np.sqrt(2)
sss = np.linalg.svd(B[:2, :2], compute_uv=False).max()
print(f"   sigma_max(B_ss) = {sss:.12f}; for w = (1,1)/sqrt2: |B_ss w - 0.5 w| = {np.abs(B[:2, :2] @ w - 0.5 * w).max():.1e},"
      f" coupling to the heralding mode w.(B_{{0_1,1}}, B_{{0_2,1}}) = {w @ B[:2, 2]:.1e}")
def smax_ex(X1): return np.linalg.svd(damp(B, [np.log(X1)], 2)[0], compute_uv=False).max()
X1s = np.linspace(0, 0.1, 1001)[1:]
print(f"   largest |sigma_max(A) - 0.5| over the 1000 values X_1 = 0.0001, 0.0002, ..., 0.1: {max(abs(smax_ex(x) - 0.5) for x in X1s):.1e}")
print("   above X_1 = 0.1: " + ", ".join(f"sigma_max(A) = {smax_ex(x):.7f} at X_1 = {x:g}" for x in (0.1 + 1e-6, 0.11, 0.2, 0.4)))
X1s = np.linspace(0, 0.45, 4501)[1:-1]
print(f"   closed form sigma_max(A) = max(0.5, 0.05 + sqrt(0.0025 + 2 X_1)) on 0 < X_1 < 0.45 (Omega): largest deviation"
      f" {max(abs(smax_ex(x) - max(0.5, 0.05 + np.sqrt(0.0025 + 2 * x))) for x in X1s):.1e}")

print("T5a loss, one heralding mode (Theorem 2), S=2: number of local maxima of p_S on a fine grid")
bad = 0
for trial in range(200):
    B = rand_B(rng, 2, 1); n = (int(rng.integers(1, 7)),); eta = float(rng.choice([0.1, 0.3, 0.6, 0.9]))
    ts = []; t = 0.0
    while moments(B, [t], 2) is not None: t += 0.05
    grid = np.unique(np.r_[np.linspace(-14, t - 0.06, 600), t - np.logspace(-1.25, -7, 200)])   # sorted, no overlap
    vals = np.array([np.log(lossy_p(B, [x], 2, n, eta)) for x in grid if moments(B, [x], 2) is not None])
    # count only where ln p_S > max - 25: far below the maximum the double-precision recursion loses all digits at small X
    # (checked against 50-digit evaluations of the spurious maxima found there, none of which is a maximum)
    ok = vals[1:-1] > vals.max() - 25
    nmax = int(np.sum((vals[1:-1] > vals[:-2]) & (vals[1:-1] > vals[2:]) & ok))
    bad += nmax > 1
print(f"   instances with more than one local maximum: {bad}/200")

print("T5b nearly ideal detectors (Prop. 5), S=2, m=2: Hessian of ln p_S at the lossy optimum and along the segment to the ideal optimum")
for trial in range(5):
    B = rand_B(rng, 2, 2); n = tuple(int(x) for x in rng.integers(1, 5, size=2))
    th_i = newton(B, 2, n, admissible_start(B, 2, 2))[0]
    for eta in (0.9, 0.99):
        th_h = newton(B, 2, np.array(n) / eta, th_i)[0]
        def L_(th): return np.log(lossy_p(B, th, 2, n, eta))
        e = 1e-4
        worst = -np.inf
        for x in np.linspace(0, 1, 6):
            th = th_i + x * (th_h - th_i)
            H = np.array([[(L_(th + e*(np.eye(2)[i]+np.eye(2)[j])) - L_(th + e*(np.eye(2)[i]-np.eye(2)[j])) - L_(th - e*(np.eye(2)[i]-np.eye(2)[j])) + L_(th - e*(np.eye(2)[i]+np.eye(2)[j])))/(4*e*e) for j in range(2)] for i in range(2)])
            worst = max(worst, np.linalg.eigvalsh(H).max())
        print(f"   trial {trial} n={n} eta={eta}: largest Hessian eigenvalue on the segment {worst:.2e}")

print("T6  scaling of p_S^max for the patterns (n,n), S=2, m=2 (local exponent -dln p/dln n)")
for trial in range(3):
    B = rand_B(rng, 2, 2)
    ns = [8, 16, 32, 64, 128]; lp = []
    th = admissible_start(B, 2, 2)
    for nn in ns:
        th = newton(B, 2, [nn, nn], th, maxit=2000)[0]
        # ln p_S = ln W_n + n.theta - Phi; W_n from Fock space is expensive, so use the Gaussian estimate ratio check instead
        Phi, nb, Sig, sm = moments(B, th, 2)
        lp.append(0.5 * np.log((2 * np.pi) ** 2 * np.linalg.det(Sig)))
    ex = np.diff(lp) / np.diff(np.log(ns))
    print(f"   trial {trial}: local exponent of the Gaussian estimate [(2pi)^m det Sigma*]^(1/2): {np.round(ex,3)}, smax at n=128 {sm:.6f}")
