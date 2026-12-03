"""Fig. S1 of the Supplemental Material: damping as exponential tilting for three sources with one heralding mode,
and the shape of the herald distribution at the optimum.

Sources (Sec. S1 and Appendix B of the paper): B = [[0, 1], [1, s_1]], theta = ln X, A = Lam B Lam, pattern n = 8,
  (a) s_1 = 0, whose heralding mode is thermal,
  (b) s_1 = 1, whose herald distribution is that of half the photon number of a squeezed vacuum,
  (c) s_1 = 0 with the displacement b = (0, 2) of the undamped source in the heralding mode, beta = Lam b.
Top row: herald distributions p_theta(k) at X = 1/4, at the optimum theta* (mean n) and beyond it (mean 4 n).
Bottom row: p_theta*(k) and its continuum limit for large n, integrated over [k - 1/2, k + 1/2]: exponential with
mean n, gamma with shape 1/2 and mean n, and Gaussian with mean n and variance Sigma*.  The distributions are
computed from the Fock amplitudes of the damped source (heralding_damping.fock.fock_amplitudes), normalized with log_norm, and
checked against the closed forms of Sec. S1.  The cumulants kappa_r of p_theta are the derivatives
d^r Phi / d theta^r of the log-partition function, evaluated exactly with SymPy."""
import os, sys
import numpy as np
import sympy as sp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import gammainc, comb
from scipy.stats import norm
from heralding_damping.data_io import output_path
from heralding_damping import damped_matrix, log_norm, mean_photon_numbers
from heralding_damping.fock import fock_amplitudes
plt.rcParams.update({'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.labelsize': 9, 'axes.titlesize': 9})

n, KMAX, KPLOT = 8, 70, 40
X_REF = 0.25

t = sp.symbols('theta', real=True)
x = sp.exp(t)
SOURCES = [dict(tag='a', title=r"$s_1=0$", s1=0.0, b=None, Phi=-sp.log(1 - x), limit='exponential'),
           dict(tag='b', title=r"$s_1=1$", s1=1.0, b=None, Phi=-sp.log(1 - 2 * x) / 2, limit='gamma'),
           dict(tag='c', title=r"$s_1=0$, displaced, $b_1=2$", s1=0.0, b=np.array([0.0, 2.0]),
                Phi=-sp.log(1 - x) + 4 * x / (1 - x), limit='gauss')]


def herald_dist(src, theta, kmax=KMAX):
    """p_theta(k), k < kmax, from the Fock amplitudes; exact because the signal mode holds at most k photons."""
    B = np.array([[0.0, 1.0], [1.0, src['s1']]], dtype=complex)
    A, beta = damped_matrix(B, [theta], src['b'])
    amp = fock_amplitudes(A, beta, (kmax + 1, kmax))
    return np.sum(np.abs(amp) ** 2, axis=0) / np.exp(log_norm(A, beta))


def mean_n(src, theta):
    B = np.array([[0.0, 1.0], [1.0, src['s1']]], dtype=complex)
    A, beta = damped_matrix(B, [theta], src['b'])
    return mean_photon_numbers(A, beta)[1]


def theta_of_mean(src, target):
    lo, hi = -12.0, (0.0 if src['s1'] == 0 else np.log(0.5)) - 1e-12
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if mean_n(src, mid) < target else (lo, mid)
    return 0.5 * (lo + hi)


def cumulants(src, theta):
    """kappa_2, kappa_3, kappa_4 = Phi'', Phi''', Phi'''' at theta."""
    return [float(sp.diff(src['Phi'], t, r).subs(t, theta).evalf(30)) for r in (2, 3, 4)]


fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.35))
styles = [(r"$X=1/4$", 'C0', '-', 'o'), (r"optimum $\theta^\star$, $\langle\hat n\rangle=n$", 'C3', '-', '*'),
          (r"beyond the optimum, $\langle\hat n\rangle=4n$", 'C4', '-.', 'o')]
k = np.arange(KPLOT + 1)
for col, src in enumerate(SOURCES):
    B = np.array([[0.0, 1.0], [1.0, src['s1']]], dtype=complex)
    # Phi of the closed form equals ln<G~|G~> of the library
    for th in (np.log(0.1), np.log(0.3)):
        A, beta = damped_matrix(B, [th], src['b'])
        assert abs(float(src['Phi'].subs(t, th)) - log_norm(A, beta)) < 1e-12
    thetas = [np.log(X_REF), theta_of_mean(src, n), theta_of_mean(src, 4 * n)]
    ax = axes[0, col]
    for (lab, c, ls, mk), th in zip(styles, thetas):
        p = herald_dist(src, th)
        if src['b'] is None:                                  # closed forms of Sec. S1
            X = np.exp(th); kk = np.arange(len(p))
            ref = (1 - X) * X ** kk if src['s1'] == 0 else np.sqrt(1 - 2 * X) * comb(2 * kk, kk) * (X / 2) ** kk
            assert np.allclose(p, ref, rtol=1e-10, atol=0)
        ax.semilogy(k, p[:KPLOT + 1], ls=ls, color=c, lw=1.3, marker='.', ms=2.5, label=lab)
        ax.plot([n], [p[n]], marker=mk, color=c, ms=11 if mk == '*' else 6.5, mfc='white', mew=1.4, zorder=5)
    ax.axvline(n, color='k', ls=':', lw=0.9)
    ax.set_ylim(2e-6, 1.5); ax.set_xlim(-0.5, KPLOT + 0.5)
    ax.set_title(f"({src['tag']})  " + src['title'])
    ax.set_xlabel(r"$k$", labelpad=1)
    if col == 0:
        ax.set_ylabel(r"$p_\theta(k)$", labelpad=1)
    # bottom row
    th = thetas[1]
    p = herald_dist(src, th)
    k2, k3, k4 = cumulants(src, th)
    g1, g2 = k3 / k2 ** 1.5, k4 / k2 ** 2
    # the moments of the computed distribution agree with the cumulants from Phi
    pl = herald_dist(src, th, kmax=500)
    kk = np.arange(len(pl)); m1 = np.sum(kk * pl)
    assert abs(m1 - n) < 1e-6 and abs(np.sum((kk - m1) ** 2 * pl) - k2) < 1e-6 * k2
    ax = axes[1, col]
    ax.bar(k, p[:KPLOT + 1], width=0.8, color='C3', alpha=0.55, label=r"$p_{\theta^\star}(k)$")
    edges = np.concatenate(([0.0], k + 0.5))
    if src['limit'] == 'exponential':
        cdf, lab = (lambda y: 1 - np.exp(-y / n)), "exponential"
    elif src['limit'] == 'gamma':
        cdf, lab = (lambda y: gammainc(0.5, y / (2 * n))), r"gamma, shape $1/2$"
    else:
        cdf, lab = (lambda y: norm.cdf((y - n) / np.sqrt(k2))), r"Gaussian"
    cell = cdf(edges[1:]) - cdf(edges[:-1])
    ax.plot(k, cell, 'k--', lw=1.0, label=lab)
    ax.plot([n], [p[n]], marker='*', color='C3', ms=11, mfc='white', mew=1.4, zorder=5)
    ax.set_xlim(-0.5, KPLOT + 0.5); ax.set_ylim(0, max(p[:KPLOT + 1].max(), cell.max()) * 1.3)
    ax.set_xlabel(r"heralding-mode photon number $k$")
    if col == 0:
        ax.set_ylabel(r"$p_{\theta^\star}(k)$", labelpad=1)
    ax.set_title(f"({'def'[col]})  " + src['title'])
    ax.legend(fontsize=7, loc='upper right', frameon=False)
    ax.text(0.95, 0.56, rf"$\Sigma^\star={k2:.1f}$" + "\n" + rf"$\gamma_1={g1:.2f}$" + "\n" + rf"$\gamma_2={g2:.2f}$",
            transform=ax.transAxes, ha='right', va='top', fontsize=7.5)
    print(f"({src['tag']}) {src['title']:32s} theta = {np.round(thetas, 4)}  X* = {np.exp(th):.6f}  "
          f"p_S^max = {p[n]:.5f}  Sigma* = {k2:.4f}  gamma1 = {g1:.4f}  gamma2 = {g2:.4f}")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=3, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 1.0),
           columnspacing=2.0)
fig.tight_layout(h_pad=0.8, w_pad=0.5, rect=(0, 0, 1, 0.955))
fig.savefig(output_path('figures/shapes.pdf'))
