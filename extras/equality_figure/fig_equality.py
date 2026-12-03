"""equality.pdf (one column; the example of Suppl. Sec. S3 (Equality bound), which the paper describes without a figure): several local maxima of p_S when sigma_max is fixed at mu instead of
bounded by it, for the example of bounded_equality.py: real B of the form (7) with s_0 = 0, s_1 = -0.3427,
s_2 = 0.5129, nu_12 = -1.5773, the pattern (1, 3) and mu = 0.9639 (17.4 dB).
(a) ln p_S over the plane of logarithmic damping parameters with the boundary sigma_max = 1 of Omega (crimson) and the
    boundary sigma_max = mu of Omega_mu (white).  White star: the maximum of p_S, which needs 12.1 dB and is therefore
    also the maximum on Omega_mu.  Red stars: the two local maxima of p_S on the boundary sigma_max = mu.  Square: the
    corner of this boundary, where the two largest singular values both equal mu.
(b) ln p_S along the boundary sigma_max = mu against theta_1 - theta_2, relative to the larger of the two maxima; the
    dotted line marks the corner.
The boundary is parametrized as in bounded_equality.py: for d = theta_1 - theta_2, sigma_max is convex in the common
shift t of theta = (t + d/2, t - d/2) and tends to |B_00| = 0 as t -> -infinity, so it crosses mu exactly once.
Output: extras/equality_figure/equality.pdf and the numbers on stdout."""
import math
import os
import sys

import numpy as np
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from heralding_damping.data_io import output_path
from heralding_damping import eq2_matrix, maximize, damped_matrix, sigma_max, log_pS
from heralding_damping.capped_tools import dB_from_sigma
from heralding_damping.weights import log_weight

plt.rcParams.update({'font.family': 'DejaVu Sans', 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.labelsize': 9,
                     'axes.titlesize': 9, 'legend.fontsize': 7})

s1, s2, nu, mu = -0.3427, 0.5129, -1.5773, 0.9639
n = np.array([1.0, 3.0])
B = eq2_matrix([s1, s2], {(0, 1): nu}).real.astype(complex)
lnW = log_weight(B, None, (1, 3))

th_star, val, info = maximize(B, n)
sm_star = sigma_max(damped_matrix(B, th_star)[0])
print(f"maximum of p_S: theta* = ({th_star[0]:.4f}, {th_star[1]:.4f}), ln p_S = {lnW + val:.6f}, "
      f"sigma_max = {sm_star:.6f} ({dB_from_sigma(sm_star):.2f} dB); mu = {mu} ({dB_from_sigma(mu):.2f} dB)")


def boundary(d):
    """The point with sigma_max = mu on the line theta_1 - theta_2 = d (bisection in the common shift)."""
    lo, hi = -60.0, 20.0
    for _ in range(80):
        t = 0.5 * (lo + hi)
        if sigma_max(damped_matrix(B, np.array([t + d / 2, t - d / 2]))[0]) < mu:
            lo = t
        else:
            hi = t
    return np.array([lo + d / 2, lo - d / 2])


def on_boundary(d):
    t = boundary(d)
    return lnW + log_pS(B, n, t), t


ds = np.linspace(-6.0, 3.0, 1801)
prof = np.array([on_boundary(d)[0] for d in ds])
curve = np.array([on_boundary(d)[1] for d in ds])
maxima, minima = [], []
for i in range(1, len(ds) - 1):
    if prof[i] > prof[i - 1] and prof[i] > prof[i + 1]:
        r = minimize_scalar(lambda d: -on_boundary(d)[0], bracket=(ds[i - 1], ds[i], ds[i + 1]), tol=1e-12)
        maxima.append((r.x, *on_boundary(r.x)))
    if prof[i] < prof[i - 1] and prof[i] < prof[i + 1]:
        r = minimize_scalar(lambda d: on_boundary(d)[0], bracket=(ds[i - 1], ds[i], ds[i + 1]), tol=1e-12)
        minima.append((r.x, *on_boundary(r.x)))
best = max(v for _, v, _ in maxima)
for d, v, t in maxima:
    sv = np.linalg.svd(damped_matrix(B, t)[0], compute_uv=False)
    print(f"local maximum on the boundary: theta = ({t[0]:.4f}, {t[1]:.4f}), theta_1 - theta_2 = {d:.4f}, "
          f"ln p_S = {v:.6f}, relative {v - best:+.4f}, singular values {np.round(sv, 6)}")
for d, v, t in minima:
    sv = np.linalg.svd(damped_matrix(B, t)[0], compute_uv=False)
    print(f"corner (local minimum on the boundary): theta = ({t[0]:.4f}, {t[1]:.4f}), theta_1 - theta_2 = {d:.4f}, "
          f"relative ln p_S {v - best:+.4f}, sigma_1 - sigma_2 = {sv[0] - sv[1]:.1e}")
print(f"ratio of the two maxima: {math.exp(best - min(v for _, v, _ in maxima)):.4f}")

N = 320
x1 = np.linspace(-3.1, -1.3, N)
x2 = np.linspace(-1.25, -0.3, N)
T1, T2 = np.meshgrid(x1, x2)
Z = np.full_like(T1, np.nan)
S = np.zeros_like(T1)
for i in range(N):
    for j in range(N):
        th = np.array([T1[i, j], T2[i, j]])
        S[i, j] = sigma_max(damped_matrix(B, th)[0])
        if S[i, j] < 1:
            Z[i, j] = lnW + log_pS(B, n, th)

fig, (ax, bx) = plt.subplots(2, 1, figsize=(3.4, 4.3), gridspec_kw={'height_ratios': [2.3, 1.0]})
lv = np.linspace(lnW + val - 2.5, lnW + val, 21)
cf = ax.contourf(T1, T2, Z, levels=lv, cmap='viridis', extend='min')
ax.contour(T1, T2, Z, levels=lv, colors='w', linewidths=0.3, alpha=0.5)
ax.contour(T1, T2, S, levels=[1.0], colors='crimson', linewidths=1.5)
ax.plot(curve[:, 0], curve[:, 1], color='w', lw=1.4)
ax.plot(*th_star, '*', ms=12, mfc='w', mec='k', mew=0.6)
for d, v, t in maxima:
    ax.plot(*t, '*', ms=10, color='C3', mec='w', mew=0.6)
for d, v, t in minima:
    ax.plot(*t, 's', ms=4, mfc='w', mec='k', mew=0.6)
ax.text(-1.42, -0.42, r'$\sigma_{\max}=1$', color='crimson', fontsize=7.5, ha='right')
ax.text(-1.52, -1.13, r'$\sigma_{\max}=\mu$', color='w', fontsize=7.5, ha='right')
ax.set_xlim(x1[0], x1[-1]); ax.set_ylim(x2[0], x2[-1])
ax.set_xlabel(r'$\theta_1=\ln X_1$'); ax.set_ylabel(r'$\theta_2=\ln X_2$')
ax.set_title(r'(a) $\ln p_S$ near the bound', fontsize=9)
cb = fig.colorbar(cf, ax=ax, label=r'$\ln p_S$')
cb.set_ticks(np.arange(-6.0, -3.4, 0.5))

bx.plot(ds, prof - best, color='k', lw=1.2)
for d, v, t in minima:
    bx.axvline(d, color='0.6', ls=':', lw=0.9)
for d, v, t in maxima:
    bx.plot([d], [v - best], '*', ms=8, color='C3', ls='none', zorder=5)
bx.set_xlim(-3.5, 0.5); bx.set_ylim(-1.2, 0.12)
bx.set_xlabel(r'$\theta_1-\theta_2$ on the boundary'); bx.set_ylabel(r'$\ln p_S-\ln p_S^{\mathrm{best}}$')
bx.set_title(r'(b) along the boundary $\sigma_{\max}=\mu$', fontsize=9)
fig.tight_layout(pad=0.3, h_pad=0.6)
fig.savefig(output_path('extras/equality_figure/equality.pdf'))
print("written extras/equality_figure/equality.pdf")
