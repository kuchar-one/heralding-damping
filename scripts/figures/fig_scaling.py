"""scaling.pdf (Fig. 5, one column, Sec. V A): maximal heralding probability for the patterns (n, ..., n) at fixed
control parameters, against n.

Lines: the Fock state |mn> from a two-mode squeezed vacuum whose idler mode is split evenly into m = 1, 2, 3 heralding
    modes, Eq. (fockm), p_S^max = N!/(N+1)^(N+1) prod_j n_j^(n_j)/n_j! with N = mn.
Markers: Newton's method (heralding_damping.maximize) and the exact herald statistics at the optimum
    (herald_statistics.pgf_array) for
    m = 3: the three sets of control parameters of Fiurasek, QST 11, 035074 (2026), Sec. 5 and Fig. 6,
           (a) s_j = i and (b) s_j = 1 with nu_12 = 6/7, nu_13 = -5/11, nu_23 = 2/3, (c) s_j = 2 with nu_jk = 1;
    m = 2: the best configuration for the pattern (3,3) of Table 1 of the same reference,
           s_1 = s_2* = -0.9462 + 0.6972i, nu_12 = 1.2394.
(a) p_S^max on logarithmic axes.  (b) The log-log slope -d ln p_S^max / d ln n: for the lines from the digamma form of
    the derivative of Eq. (fockm), for the markers from consecutive n, plotted at their geometric mean.  Dashed lines:
    (m+1)/2.
The log gives, for every n, p_S^max, the log-log slope, the ratio of 1/p_S^max to the Gaussian estimate
[(2 pi)^m det Sigma*]^(1/2) of Eq. (clt), the singular values of A at the optimum (only the largest tends to one), the
mean photon number sigma_2^2/(1 - sigma_2^2) of the second most squeezed normal mode, det Sigma* / n^(m+1) and the
eigenvalues of Sigma*/n (one grows as n, the others tend to constants).  For n <= 4 the value is checked against the
exact weight of weights.py.
Output: figures/scaling.pdf and fig_scaling.log (via stdout)."""
import math
import os
import sys

import numpy as np
from scipy.special import digamma
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple

from heralding_damping.data_io import output_path
from heralding_damping import eq2_matrix, maximize, damped_matrix, photon_covariance, log_pS
from heralding_damping.herald_statistics import pgf_array
from heralding_damping.weights import log_weight

plt.rcParams.update({'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.labelsize': 9, 'axes.titlesize': 9,
                     'legend.fontsize': 7})


def ln_pmax_fock(m, n):
    N = m * n
    return math.lgamma(N + 1) - (N + 1) * math.log(N + 1) + m * (n * math.log(n) - math.lgamma(n + 1))


def exponent_fock(m, n):
    """-d ln p_S^max / d ln n for Eq. (fockm) with n_j = n, continuous in n."""
    n = np.asarray(n, float)
    return -m * n * (digamma(m * n + 1) - digamma(n + 1) - np.log((m * n + 1) / n))


NS3 = list(range(1, 13)) + [14, 16, 20, 24, 28, 32, 40, 48]
NS2 = list(range(1, 17)) + [20, 24, 32, 40, 48, 64, 80, 96, 128]
NU3 = {(0, 1): 6 / 7, (0, 2): -5 / 11, (1, 2): 2 / 3}
CONFIGS = [
    ("m = 3, (a) s_j = i", 3, eq2_matrix([1j, 1j, 1j], NU3), NS3, 'o'),
    ("m = 3, (b) s_j = 1", 3, eq2_matrix([1.0, 1.0, 1.0], NU3), NS3, 's'),
    ("m = 3, (c) s_j = 2, nu_jk = 1", 3, eq2_matrix([2.0, 2.0, 2.0], {(0, 1): 1.0, (0, 2): 1.0, (1, 2): 1.0}), NS3, '^'),
    ("m = 2, s_1 = s_2* = -0.9462+0.6972i, nu_12 = 1.2394", 2, eq2_matrix([-0.9462 + 0.6972j, -0.9462 - 0.6972j], {(0, 1): 1.2394}), NS2, 'D'),
]

results = []
for label, m, B, ns, mk in CONFIGS:
    print(label)
    rows = []
    prev = None
    theta = None
    for n in ns:
        pat = np.array([n] * m, float)
        th, val, info = maximize(B, pat)
        p = float(np.real(pgf_array(B, th, (n,) * m)[(n,) * m]))
        A = damped_matrix(B, th)[0]
        sv = np.linalg.svd(A, compute_uv=False)
        S = np.real(photon_covariance(A)[1:, 1:])
        detS = float(np.linalg.det(S))
        est = 0.5 * (m * math.log(2 * math.pi) + math.log(detS))
        check = ""
        if n <= 4:
            p_w = math.exp(log_weight(B, None, tuple([n] * m)) + log_pS(B, pat, th))
            check = f", exact weight {p_w:.6e}"
        slope = "" if prev is None else f", log-log slope {-(math.log(p) - math.log(prev[1])) / math.log(n / prev[0]):.3f}"
        print(f"  n = {n:3d}: p_S^max = {p:.6e}{check}{slope}, 1/p_S^max over the estimate {math.exp(-math.log(p) - est):.4f}, "
              f"singular values {np.round(sv, 4)}, <n> of the second normal mode {sv[1] ** 2 / (1 - sv[1] ** 2):.3f}, "
              f"det Sigma*/n^(m+1) = {detS / n ** (m + 1):.4g}, eigenvalues of Sigma*/n {np.round(np.linalg.eigvalsh(S) / n, 3)}")
        rows.append((n, p))
        prev = (n, p)
    results.append((label, m, mk, rows))

print("Fock state from the split two-mode squeezed vacuum, Eq. (fockm): log-log slopes")
for m in (1, 2, 3):
    print(f"  m = {m}: " + ", ".join(f"n = {k}: {float(exponent_fock(m, k)):.3f}" for k in (1, 4, 16, 64, 128))
          + f"   [(m+1)/2 = {(m + 1) / 2}]")

cols = {1: '0.45', 2: 'C0', 3: 'C1'}
fig, (ax, bx) = plt.subplots(2, 1, figsize=(3.4, 4.1), sharex=True, gridspec_kw={'height_ratios': [1.75, 1.0]})
nn = np.geomspace(1, 128, 400)
nint = np.arange(1, 129)
for m in (1, 2, 3):
    ax.plot(nint, [math.exp(ln_pmax_fock(m, int(k))) for k in nint], color=cols[m], lw=1.2, zorder=1)
    bx.plot(nn, exponent_fock(m, nn), color=cols[m], lw=1.2, zorder=1)
    bx.axhline((m + 1) / 2, color=cols[m], lw=0.7, ls='--', zorder=0)
for label, m, mk, rows in results:
    x = np.array([r[0] for r in rows], float)
    y = np.array([r[1] for r in rows])
    ax.plot(x, y, mk, ms=3.4, mfc='none', mec=cols[m], mew=0.85, ls='none', zorder=2)
    xm = np.sqrt(x[1:] * x[:-1])
    sl = -np.diff(np.log(y)) / np.diff(np.log(x))
    bx.plot(xm, sl, mk, ms=3.0, mfc='none', mec=cols[m], mew=0.8, ls='none', zorder=2)
for m, yy in ((1, 2.9e-3), (2, 7.0e-5), (3, 2.0e-6)):
    ax.text(140, yy, rf'$m={m}$', color=cols[m], fontsize=7.5, ha='left', va='center')
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlim(0.85, 330)
ax.set_ylim(4e-7, 0.5)
ax.set_ylabel(r'$p_S^{\max}$ for the pattern $(n,\dots,n)$')
ax.set_title(r'(a) maximal heralding probability', fontsize=9)
mk3 = [Line2D([0], [0], color=cols[3], marker=k, ms=3.4, mfc='none', ls='none') for k in ('o', 's', '^')]
handles = [Line2D([0], [0], color='0.3', lw=1.2),
           Line2D([0], [0], color=cols[2], marker='D', ms=3.4, mfc='none', ls='none'),
           tuple(mk3)]
labels = [r'Fock state', r'$m=2$, pattern $(3,3)$', r'$m=3$, $s_j=i,1,2$']
ax.legend(handles, labels, loc='lower left', handlelength=2.6, borderaxespad=0.2, frameon=False,
          handler_map={tuple: HandlerTuple(ndivide=None, pad=0.15)})
bx.set_xlabel(r'photons per heralding mode $n$')
bx.set_ylabel(r'$-\mathrm{d}\ln p_S^{\max}/\mathrm{d}\ln n$')
bx.set_title(r'(b) log-log slope', fontsize=9)
bx.set_ylim(0.65, 2.3)
bx.set_yticks([1.0, 1.5, 2.0])
for m in (1, 2, 3):
    bx.text(140, (m + 1) / 2 + 0.03, rf'$m={m}$', color=cols[m], fontsize=7.5, ha='left', va='bottom')
fig.tight_layout(pad=0.3, h_pad=0.6)
fig.savefig(output_path('figures/scaling.pdf'))
print("written figures/scaling.pdf")
