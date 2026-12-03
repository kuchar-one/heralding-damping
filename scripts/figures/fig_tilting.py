"""Fig. 2: damping as exponential tilting, one heralding mode.  Generator B = [[0, 1], [1, 0]]
(s_1 = 0), damping theta = ln X, A = [[0, e^{theta/2}], [e^{theta/2}, 0]]: a two-mode squeezed vacuum whose
heralding mode is thermal with y = X = e^theta; Omega = (-inf, 0); target n = 5.  Three panels linked by
color and marker, one shared legend: (a) tilted herald distributions p_theta(k) at four points of the
family, (b) p_S(theta) = p_theta(n), (c) <n>(theta) on a logarithmic scale."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, sys
import matplotlib.gridspec as gridspec
from heralding_damping.data_io import output_path
plt.rcParams.update({'xtick.labelsize': 9, 'ytick.labelsize': 9, 'axes.labelsize': 10, 'axes.titlesize': 10})

lam, n = 1.0, 5
u_max = 0.0                                             # boundary: sigma_max = e^{theta/2} = 1
X_ref = 0.16                                            # the point X = 0.16 (<n> = 0.19) used for the comparison

def y_of_u(u):
    return lam**2 * np.exp(u)

def p_k(u, k):                                          # geometric herald distribution
    y = y_of_u(u); return (1 - y) * y**k

def mean_n(u):
    y = y_of_u(u); return y / (1 - y)

def u_of_mean(nbar):                                    # inverse of mean_n
    y = nbar / (nbar + 1); return np.log(y / lam**2)

# four points of the family: undamped, below the optimum (<n> = 1/2), optimal (<n> = n), beyond it (<n> = 50)
tilts = [dict(u=np.log(X_ref),  label=r"$\langle\hat n\rangle=0.19$ ($X=0.16$)",              color='C0', ls='-',  marker='o'),
         dict(u=u_of_mean(0.5), label=r"$\langle\hat n\rangle=1/2$",       color='C2', ls='--', marker='o'),
         dict(u=u_of_mean(n),   label=r"optimum, $\langle\hat n\rangle=5$", color='C3', ls='-',  marker='*'),
         dict(u=u_of_mean(50.), label=r"$\langle\hat n\rangle=50$",       color='C4', ls='-.', marker='o')]

fig = plt.figure(figsize=(8.2, 2.75))
gs = gridspec.GridSpec(1, 3, width_ratios=[1.8, 1, 1], figure=fig, left=0.07, right=0.98, bottom=0.25, top=0.88, wspace=0.3)
ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1])
ax3 = fig.add_subplot(gs[2])

k = np.arange(0, 16)
handles = []
for t in tilts:
    h, = ax1.semilogy(k, p_k(t['u'], k), ls=t['ls'], color=t['color'], lw=1.6, marker='.', ms=4, label=t['label'])
    handles.append(h)
    ms = 13 if t['marker'] == '*' else 9
    ax1.plot([n], [p_k(t['u'], n)], marker=t['marker'], color=t['color'], ms=ms, mfc='white', mew=1.8, zorder=5)
ax1.axvline(n, color='k', ls=':', lw=1)
ax1.text(n + 0.2, 1.6, rf"target $n={n}$", fontsize=8, color='0.3', ha='left', va='bottom')
ax1.annotate(r"$p_S=8.8\times10^{-5}$", xy=(n, p_k(np.log(X_ref), n)), xytext=(9.6, 2.9e-5),
             fontsize=8.5, color='C0', arrowprops=dict(arrowstyle='-', color='C0', lw=0.8))
ax1.annotate(r"$p_S^{\max}=0.067$",
             xy=(n, p_k(tilts[2]['u'], n)), xytext=(6.0, 0.38), fontsize=8.5, color='C3', arrowprops=dict(arrowstyle='-', color='C3', lw=0.8))
ax1.set_ylim(2e-5, 4.5); ax1.set_xlim(-0.5, 15.5)
ax1.set_xticks([0, 5, 10, 15]); ax1.set_xlabel(r"heralding-mode photon number $k$"); ax1.set_ylabel(r"$p_\theta(k)$", labelpad=1)
ax1.set_title(r"(a)  tilted herald distributions")

u_lo = np.log(X_ref) - 0.12
uu = np.linspace(u_lo, u_max - 1e-4, 800)
# (b) the objective
ax2.semilogy(uu, p_k(uu, n), color='C3', lw=1.8)
for t in tilts:
    ms = 14 if t['marker'] == '*' else 9
    ax2.plot([t['u']], [p_k(t['u'], n)], marker=t['marker'], color=t['color'], ms=ms, mfc='white', mew=1.8, zorder=5)
ax2.axvspan(u_max, u_max + 0.16, facecolor='0.88', hatch='///', edgecolor='0.6', lw=0)
ax2.axvline(tilts[2]['u'], color='k', ls=':', lw=1)
ax2.text(tilts[2]['u'] - 0.04, 4e-5, r"$\theta^\star$", fontsize=9, ha='right')
ax2.text(u_max + 0.08, 0.04, r"$\sigma_{\max}\geq1$", fontsize=8.5, color='0.25', ha='center', va='bottom', rotation=90, transform=ax2.get_xaxis_transform())
ax2.set_xlim(u_lo, u_max + 0.16); ax2.set_ylim(2e-5, 0.3)
ax2.set_xlabel(r"$\theta=\ln X$"); ax2.set_ylabel(r"$p_S(\theta)=p_\theta(n)$", labelpad=1)
ax2.set_title(r"(b)  heralding probability")
ax2.set_facecolor('#f2f5fb')

# (c) the mean photon number, logarithmic scale
ax3.semilogy(uu, mean_n(uu), color='C3', lw=1.8)
for t in tilts:
    ms = 14 if t['marker'] == '*' else 9
    ax3.plot([t['u']], [mean_n(t['u'])], marker=t['marker'], color=t['color'], ms=ms, mfc='white', mew=1.8, zorder=5)
ax3.axhline(n, color='k', ls=':', lw=1)
ax3.axvline(tilts[2]['u'], color='k', ls=':', lw=1)
ax3.text(u_lo + 0.08, n * 1.4, rf"$n={n}$", fontsize=8)
ax3.axvspan(u_max, u_max + 0.16, facecolor='0.88', hatch='///', edgecolor='0.6', lw=0)
ax3.text(u_max + 0.08, 0.04, r"$\sigma_{\max}\geq1$", fontsize=8.5, color='0.25', ha='center', va='bottom', rotation=90, transform=ax3.get_xaxis_transform())
ax3.set_xlim(u_lo, u_max + 0.16); ax3.set_ylim(0.08, 300)
ax3.set_xlabel(r"$\theta=\ln X$"); ax3.set_ylabel(r"$\langle\hat n\rangle$", labelpad=1)
ax3.set_title(r"(c)  mean photon number")
ax3.set_facecolor('#f2f5fb')

fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=9, frameon=False, handlelength=2.2, columnspacing=1.6, bbox_to_anchor=(0.5, -0.005))
fig.savefig(output_path('figures/tilting.pdf'))
for t in tilts:
    print(f"{t['label']:50s} theta={t['u']:.4f}  <n>={mean_n(t['u']):.4f}  p_S={p_k(t['u'], n):.4e}  p(0)={p_k(t['u'], 0):.3f}")
ts, t0 = tilts[2]['u'], np.log(X_ref)                   # KL(p_theta* || p_theta0) = n (theta* - theta0) - [Phi(theta*) - Phi(theta0)], Phi = -ln(1 - y)
kl = n * (ts - t0) + np.log(1 - y_of_u(ts)) - np.log(1 - y_of_u(t0))
print("boundary theta_max =", u_max, " theta* =", ts, " gain", p_k(ts, n) / p_k(t0, n), " exp(KL) =", np.exp(kl), " KL =", kl)
