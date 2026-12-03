"""Number of trials under a squeezing bound, decibel by decibel: exact ln(1/p_S^max) against the number of detected
photons N for scaled patterns c n0 (c = 1, 2, ...), m = 1 (thermal and squeezed classes), m = 2 and m = 3 random
instances of the distribution of Table S1, and the family n_j = 1 with m = N (s = nu = 0).  Absolute p_S from the
herald generating function (lossy_nb with eta = 1)."""
import sys, os, json, time
import numpy as np
from heralding_damping.data_io import output_path

from heralding_damping import eq2_matrix, maximize, maximize_capped, damped_matrix, sigma_max, log_pS
from heralding_damping.capped_tools import random_instance
from heralding_damping.capped_tools import mu_from_dB as _mu_from_dB

def mu_from_dB(dB):
    return 1.0 if dB is None else _mu_from_dB(dB)
from heralding_damping import lossy_nb as L
from scipy.special import gammaln

def lnp_abs(B, theta, n):
    m = len(n)
    if m in (2, 3):
        return L.lnp(B, theta, tuple(int(v) for v in n), 1.0, 0.0, cap=1.0)
    raise ValueError

def lnp_abs_m1(s0, X, nn):
    # one mode: p_S = W_n X^n sqrt(F), W_n from the core-state norm; B = [[0,1],[1,s0]]
    # use the two-mode helper with a dummy second mode is not possible; closed form via PGF recursion in 1D
    a = np.array([1.0])
    # F(Y) = det(I - B K B^dag K) for m=1: (1 - (1+|s0|)Y)(1 - (1-|s0|)Y) for real s0
    s = abs(s0)
    def F(Y): return (1 - (1 + s) * Y) * (1 - (1 - s) * Y)
    # coefficients of F(X y) = 1 + c1 y + c2 y^2
    c1 = -(2) * X; c2 = (1 - s * s) * X * X
    H = np.zeros(nn + 1); H[0] = 1.0
    P = [1.0, c1, c2]
    for d in range(1, nn + 1):
        acc = 0.0
        for l in (1, 2):
            if l <= d:
                acc += (0.5 * l - d) * P[l] * H[d - l]
        H[d] = acc / d
    return float(np.log(H[nn] * np.sqrt(F(X))))

dBs = list(range(3, 31))
out = output_path("data/trials_bounded.jsonl")
fh = open(out, "w")
# m = 1 classes
for s0 in (0.0, 1.0):
    B = np.array([[0, 1], [1, s0]], dtype=complex)
    rec = dict(family=f"m1_s{s0}", rows=[])
    for dB in [None] + dBs:
        mu = mu_from_dB(dB)
        vals = []
        for nn in range(1, 121):
            # optimum X for m = 1 with a bound: X <= X_cap where smax = mu
            th, v, info = maximize(B, [float(nn)])
            if dB is not None and sigma_max(damped_matrix(B, th)[0]) > mu:
                th, info = maximize_capped(B, np.array([float(nn)]), mu)
            vals.append((nn, lnp_abs_m1(s0, float(np.exp(th[0])), nn)))
        rec["rows"].append(dict(dB=dB, N=[v[0] for v in vals], lnp=[v[1] for v in vals]))
    fh.write(json.dumps(rec) + "\n"); fh.flush(); print(rec["family"], flush=True)
# m = 2, 3 random instances, patterns scaled
for m, ninst, cmax in ((2, 12, 14), (3, 8, 9)):
    rng = np.random.default_rng(20260930 + m)
    for inst in range(ninst):
        B, n0 = random_instance(rng, m, "complex")
        rec = dict(family=f"m{m}_inst{inst}", n0=n0.tolist(), rows=[])
        for dB in [None] + dBs:
            mu = mu_from_dB(dB)
            vals = []
            prev = None
            for c in range(1, cmax + 1):
                n = c * n0
                if dB is None:
                    th, v, info = maximize(B, n)
                else:
                    th, v, info = maximize(B, n)
                    if sigma_max(damped_matrix(B, th)[0]) > mu:
                        th, info = maximize_capped(B, n, mu)
                vals.append((float(n.sum()), lnp_abs(B, th, n)))
            rec["rows"].append(dict(dB=dB, N=[v[0] for v in vals], lnp=[v[1] for v in vals]))
        fh.write(json.dumps(rec) + "\n"); fh.flush(); print(rec["family"], flush=True)
# n_j = 1, m = N, s = nu = 0 (collective heralding mode): exact p_S^max = N!/(N+1)^(N+1) without a bound;
# with a bound, the collective mode is a two-mode squeezed vacuum with total herald photon number geometric: the bound
# acts on the single nonzero singular value, so p_S^max = N! mu^(2N) (1 - mu^2) / 1 when active (times multinomial 1)
rec = dict(family="mN_nj1_s0", rows=[])
for dB in [None] + dBs:
    mu = mu_from_dB(dB)
    Ns = list(range(1, 61)); lv = []
    for N in Ns:
        Xc = N / (N + 1.0)                     # optimal total thermal parameter
        if dB is not None:
            Xc = min(Xc, mu * mu)
        # total herald number geometric: P(N_tot = N) = Xc^N (1 - Xc); shared multinomially with equal weights 1/N
        lv.append(float(N * np.log(Xc) + np.log(1 - Xc) + gammaln(N + 1) - N * np.log(N)))
    rec["rows"].append(dict(dB=dB, N=Ns, lnp=lv))
fh.write(json.dumps(rec) + "\n"); fh.close()
print("done")
