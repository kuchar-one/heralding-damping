"""Numbers of the paper that follow from closed forms rather than from a scan (output: analytic_numbers.log).

(The bounds of Proposition 3, Appendix D, are evaluated in trials_bounds.py.)
1. One heralding mode (Supplemental Material S1): herald statistics, optimum and bounded optimum for s_1 = 0 (Fock
   state) and s_1 = 1, checked against the general solvers, and the exact asymptotic growth rates under a bound,
   together with n_j = 1, m = N.
2. The non-concavity of ln p_S in X for the instance of Fig. 3, pattern (1,1) (a remark, not quoted in the paper).
3. The Gaussian estimate (22) of Sec. V A for the configuration (4,3) of Fiurasek (2026) with nu = -3.1118 and scaled patterns
   (Suppl. Sec. S1, Limits of the Gaussian estimate).
4. The range of the fitted growth rates of trials_summary.json in units of ln(1/mu) (Sec. V B, Suppl. Sec. S1).
5. Mean photon numbers of the heralding modes at the several-maxima examples.
6. The determinant identity used by the dimension count of the polynomial route (extras/polynomial_route; not in
   the paper)."""
import math, os, sys, json
import numpy as np
from heralding_damping import eq2_matrix, maximize, maximize_capped, damped_matrix, sigma_max, photon_covariance, mean_photon_numbers, log_pS
from heralding_damping.herald_statistics import pgf_array
from heralding_damping.qst_configs import ROWS
from heralding_damping.data_io import DATA

def mu_of(dB):
    g = 10 ** (dB / 10)
    return (g - 1) / (g + 1)

def dB_of(mu):
    return 10 * math.log10((1 + mu) / (1 - mu))

print("== 1. One heralding mode")
for n in (1, 5, 20):
    # s_1 = 0: geometric statistics p(k) = (1-X) X^k, X* = n/(n+1), p_S^max = n^n/(n+1)^(n+1)
    B0 = np.array([[0, 1], [1, 0]], dtype=complex)
    th = maximize(B0, [float(n)])[0]
    X = math.exp(th[0])
    print(f"  s1=0, n={n}: X* = {X:.10f} (n/(n+1) = {n/(n+1):.10f}), p_S^max = {(1-X)*X**n:.6e} (n^n/(n+1)^(n+1) = {n**n/(n+1)**(n+1):.6e})")
    # s_1 = 1: p(k) = (1-2X)^(1/2) C(2k,k) (X/2)^k on X < 1/2, <k> = X/(1-2X), X* = n/(2n+1), Sigma* = n(2n+1)
    B1 = np.array([[0, 1], [1, 1]], dtype=complex)
    th = maximize(B1, [float(n)])[0]
    X = math.exp(th[0]); A = damped_matrix(B1, th)[0]
    p = math.sqrt(1 - 2 * X) * math.comb(2 * n, n) * (X / 2) ** n
    P = pgf_array(B1, th, (n,))
    print(f"  s1=1, n={n}: X* = {X:.10f} (n/(2n+1) = {n/(2*n+1):.10f}), Sigma* = {photon_covariance(A)[1, 1]:.6f} (n(2n+1) = {n*(2*n+1)}), "
          f"p_S^max closed form {p:.6e}, herald statistics {float(np.real(P[n])):.6e}")
print("  bounded optimum for s1 = 1: sigma_max = [X + (X^2 + 4X)^(1/2)]/2 <= mu  <=>  X <= X_mu = mu^2/(1+mu)")
for dB in (10,):
    mu = mu_of(dB); Xmu = mu * mu / (1 + mu)
    B1 = np.array([[0, 1], [1, 1]], dtype=complex)
    th, info = maximize_capped(B1, np.array([30.0]), mu)
    print(f"  {dB} dB, n = 30: barrier optimum X = {math.exp(th[0]):.8f}, X_mu = {Xmu:.8f}, sigma_max = {sigma_max(damped_matrix(B1, th)[0]):.8f}")
print("  exact asymptotic rates of ln(1/p_S^max(mu)) per detected photon:")
print("   dB  ln(1/mu)  s1=0: 2ln(1/mu)  s1=1: -ln[2mu^2/(1+mu)]  (ratio)  m=N: 1+2ln(1/mu)")
for dB in (6, 8, 10, 12):
    mu = mu_of(dB); L = math.log(1 / mu); r1 = -math.log(2 * mu * mu / (1 + mu))
    print(f"   {dB:2d}  {L:.4f}    {2*L:.4f}             {r1:.4f}                 ({r1/L:.3f})   {1 + 2*L:.4f}")
print("  prefactor of p_S^max(mu) for s1 = 1: (1-2X_mu)^(1/2) C(2n,n)/4^n ~ (1-2X_mu)^(1/2) (pi n)^(-1/2), so a finite-window slope exceeds the rate by about 1/(2n)")

print("== 2. Fig. 3 instance (pattern (1,1)): ln p_S in X (not quoted in the paper)")
B = eq2_matrix([0.4, -0.3], {(0, 1): 0.6}).real
n = np.array([1.0, 1.0])
X = np.array([0.36, 0.36]); th = np.log(X); A = damped_matrix(B, th)[0]
Sig = photon_covariance(A)[1:, 1:]; mean = mean_photon_numbers(A)[1:]
H_X = np.diag(1 / X) @ (-Sig - np.diag(n - mean)) @ np.diag(1 / X)
print(f"  X = {X}: sigma_max = {sigma_max(A):.5f} ({dB_of(sigma_max(A)):.1f} dB), eigenvalues of the Hessian in X: {np.linalg.eigvalsh(H_X)}")
print("  (the Hessian in X is D^-1 [-Sigma - diag(n - <n>)] D^-1 with D = diag(X); ln p_S is concave in X where Sigma + diag(n - <n>) >= 0)")
# where on Omega is ln p_S not concave in X?  300 x 300 grid of theta in [-6, 0]^2 inside Omega
smin_nonconcave = np.inf; count = 0; inside = 0
for t1 in np.linspace(-6, 0, 300):
    for t2 in np.linspace(-6, 0, 300):
        Ag = damped_matrix(B, np.array([t1, t2]))[0]
        sg = sigma_max(Ag)
        if sg >= 1:
            continue
        inside += 1
        Sg = photon_covariance(Ag)[1:, 1:]; mg = mean_photon_numbers(Ag)[1:]
        if np.linalg.eigvalsh(Sg + np.diag(n - mg))[0] < 0:
            count += 1; smin_nonconcave = min(smin_nonconcave, sg)
print(f"  grid of {inside} admissible points in [-6, 0]^2: ln p_S is not concave in X at {count} of them, all with sigma_max >= {smin_nonconcave:.4f}")

print("== 3. Gaussian estimate of Sec. V A for the configuration (4,3) with nu = -3.1118 (row 14 of qst_configs.ROWS)")
n1, n2, nu, s1, s2, *_ = ROWS[14]
B = eq2_matrix([s1, s2], {(0, 1): nu})
for c in (1, 2, 3, 4):
    nn = np.array([4 * c, 3 * c], float)
    th = maximize(B, nn)[0]
    S = photon_covariance(damped_matrix(B, th)[0])[1:, 1:]
    est = ((2 * math.pi) ** 2 * np.linalg.det(S)) ** -0.5
    exact = float(np.real(pgf_array(B, th, (4 * c, 3 * c))[4 * c, 3 * c]))
    print(f"  pattern ({4*c},{3*c}), N = {7*c}: exact p_S^max = {exact:.4e}, estimate = {est:.4e}, ratio = {exact/est:.3g}")
th = maximize(B, np.array([4.0, 3.0]))[0]
P = np.real(pgf_array(B, th, (6, 5)))
print(f"  herald statistics at the optimum for (4,3): p(4,3) = {P[4, 3]:.4e}, p(5,3) = {P[5, 3]:.4e}, p(4,4) = {P[4, 4]:.4e}, "
      f"p(3,3) = {P[3, 3]:.4e}, p(5,4) = {P[5, 4]:.4e}")
print(f"  patterns that lose one photon to register as (4,3): p(5,3)/p(4,3) = {P[5, 3] / P[4, 3]:.1f}, p(4,4)/p(4,3) = {P[4, 4] / P[4, 3]:.1f} "
      f"(Sec. S4, low fidelity of this configuration under loss)")

print("== 4. Growth rates of trials_summary.json in units of ln(1/mu), random m = 2 and 3, 6-12 dB")
T = json.load(open(os.path.join(DATA, "trials_summary.json")))
for key, label in (("rate", "straight-line slopes over the largest third"), ("rate_logfit", "fits a + b N + c ln N over the largest half")):
    ratios = [v[key] / T[d]["ln_inv_mu"] for d in ("6", "8", "10", "12") for k, v in T[d]["rows"].items() if k.startswith(("m2_", "m3_"))]
    print(f"  {label}: {min(ratios):.3f} to {max(ratios):.3f}")

print("== 5. Mean photon numbers of the heralding modes at the several-maxima examples (points of detection_rate_fidelity.json)")
Dr = json.load(open(os.path.join(DATA, "detection_rate_fidelity.json")))
for ex in Dr["examples"]:
    Bx = eq2_matrix([ex["s"], ex["s"]], {(0, 1): ex["nu"]}).real
    parts = []
    for row in ex["rows"]:
        Ax = damped_matrix(Bx, np.array(row["theta"]))[0]
        parts.append(f"{row['label']}: sum <n_j> = {float(np.sum(mean_photon_numbers(Ax)[1:])):.2f}")
    print(f"  s={ex['s']}, nu={ex['nu']}, n={tuple(ex['n'])}, eta={ex['eta']}, bound={ex['dB']} dB: " + "; ".join(parts))
from heralding_damping.fidelity_tools import fidelity
dev = 0.0
for ex in Dr["examples"]:
    Bx = eq2_matrix([ex["s"], ex["s"]], {(0, 1): ex["nu"]}).real
    K = max(60, 3 * max(ex["n"])) + 24
    for row in ex["rows"]:
        F, p = fidelity(Bx, np.array(row["theta"]), tuple(ex["n"]), ex["eta"], K=K)
        dev = max(dev, abs(F - row["F"]), abs(p / row["p"] - 1))
print(f"  truncation check: 24 more photons per heralding mode change F and the relative p_S at these points by at most {dev:.1e}")

print("== 6. Dimension count of the polynomial route (not in the paper): det J = (-1)^(m+1) det(K)^2 det N with N = [[B*, K^-1], [K^-1, B]], and equal kernel dimensions")
rng7 = np.random.default_rng(1)
for m in (1, 2, 3, 4):
    Bm = rng7.normal(size=(m + 1, m + 1)) + 1j * rng7.normal(size=(m + 1, m + 1)); Bm = Bm + Bm.T; Bm[0, 0] = 0
    X = rng7.normal(size=m) + 1j * rng7.normal(size=m)
    K = np.diag(np.concatenate(([1.0], X)))
    J = np.eye(m + 1) - Bm @ K @ Bm.conj().T @ K
    Ki = np.linalg.inv(K)
    N = np.block([[Bm.conj(), Ki], [Ki, Bm]])
    lhs = np.linalg.det(J); rhs = (-1) ** (m + 1) * np.linalg.det(K) ** 2 * np.linalg.det(N)
    # a matrix N with a kernel gives a kernel of J: N (x, y) = 0 <=> y = -K B* x and J (K^-1 x) = 0
    print(f"  m = {m}: |det J - (-1)^(m+1) det(K)^2 det N| / |det J| = {abs(lhs - rhs) / abs(lhs):.1e}")
