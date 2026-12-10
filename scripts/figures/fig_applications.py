"""applications_fock_idler.pdf and applications_chain_bound.pdf: the published schemes of scripts/applications/
(figures of the section "Application to published schemes" of the Supplemental Material of the journal version; not in
arXiv:2611.36011v1).
applications_fock_idler.pdf, three panels: the amplifier with a heralded Fock-state idler of Turek, Sun and Yao,
arXiv:2605.23617, Table V, for the eight settings (M, n) (their (m, n)); data applications_turek_opa.json and
applications_turek_opa_lossy.json.
(a) heralding probability of the published source, after re-tuning the pump of the Fock-state source alone, and at
    the damping optimum (ideal detection);
(b) largest normal-mode squeezing of the published source (line), of the damping optimum with ideal detection, and of
    the equal-fidelity optimum for detectors of efficiency 0.95;
(c) gain of the damping optimum with ideal detection, and the largest gain at the fidelity of the published source
    for detectors of efficiency 0.99, 0.95 and 0.90.
applications_chain_bound.pdf, two panels:
(a) iterated amplifier scheme of Erkilic et al., npj Quantum Inf. 12, 157 (2026), one photon per round: ratio of the
    heralding probabilities of the single round and of the chain of R rounds, (sum_j a_j^2)^R / (R! prod_j a_j^2) with
    a_j = tanh(xi) / cosh(xi)^(R-j), for xi = 0.3541 (the ratio does not depend on the seed), and its lower limit
    R^R / R! for equal couplings;
(b) sources limited by the available squeezing (Larsen et al., Nature 642, 587 (2025), three patterns; Aghaee Rad et
    al., Nature 638, 912 (2025), n = 2): gain of the bounded damping optimum over the design against the squeezing
    bound; data applications_squeezing_limited.json.
Every series has its own marker or line style, so that the figures do not rely on color alone."""
import json, math, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from heralding_damping.data_io import output_path, DATA

def load(name):
    with open(os.path.join(DATA, name)) as fh:
        return json.load(fh)

plt.rcParams.update({'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 7})

# ---------------------------------------------------------------- amplifier with a heralded Fock-state idler
ideal, lossy = load("applications_turek_opa.json"), load("applications_turek_opa_lossy.json")
keys = list(ideal)
x = np.arange(len(keys))
labels = [f"({k})" for k in keys]
PUBLISHED_DB = 14.74                                        # largest normal-mode squeezing of the published source (turek_opa.log)
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35))
ax = axes[0]
p0 = np.array([ideal[k]["p0"] for k in keys]); p1 = np.array([ideal[k]["p_opt"] for k in keys])
pump = np.array([ideal[k]["pump_only"] for k in keys])
ax.vlines(x, p0, p1, color='0.75', lw=0.8, zorder=1)
ax.plot(x, p0, 'o', ms=4.5, mfc='white', mec='k', mew=0.9, label="published")
ax.plot(x, p0 * pump, '^', ms=4.5, mfc='white', mec='C1', mew=0.9, label="pump re-tuned")
ax.plot(x, p1, 's', ms=4.5, color='C0', label="damping optimum")
ax.set_yscale('log'); ax.set_ylim(1e-8, 1.0); ax.set_ylabel(r"heralding probability $p_S$")
ax.legend(loc='lower left', frameon=False, handletextpad=0.2, borderaxespad=0.3, labelspacing=0.3)
ax = axes[1]
sq = np.array([ideal[k]["squeezing_dB"][0] for k in keys])
sq95 = np.array([lossy[k]["0.95"]["equal F"]["squeezing_dB"] for k in keys])
ax.axhline(PUBLISHED_DB, color='k', lw=0.9, ls='--', label="published")
ax.plot(x, sq, 's', ms=4.5, color='C0', label="damping optimum")
ax.plot(x, sq95, 'D', ms=4.2, mfc='white', mec='C2', mew=0.9, label=r"equal fidelity, $\eta=0.95$")
ax.set_ylim(0, 16.5); ax.set_ylabel("largest squeezing (dB)")
ax.legend(loc='lower left', frameon=False, handletextpad=0.3, borderaxespad=0.3, labelspacing=0.3)
ax = axes[2]
ax.plot(x, [ideal[k]["gain"] for k in keys], 's', ms=4.5, color='C0', label=r"ideal detection")
for eta, mk, col in (("0.99", 'o', 'C3'), ("0.95", 'D', 'C2'), ("0.90", 'v', 'C4')):
    ax.plot(x, [lossy[k][eta]["equal F"]["gain"] for k in keys], mk, ms=4.2, mfc='white', mec=col, mew=0.9, label=rf"$\eta={eta}$")
ax.set_yscale('log'); ax.set_ylim(1, 1e6); ax.set_ylabel("gain")
ax.legend(loc='upper left', frameon=False, handletextpad=0.2, borderaxespad=0.3, labelspacing=0.3)
for ax, tag in zip(axes, "abc"):
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=90); ax.set_xlim(-0.6, len(keys) - 0.4)
    ax.set_xlabel(r"setting $(M,n)$"); ax.set_title(f"({tag})", loc='left', pad=3)
fig.tight_layout(pad=0.3, w_pad=1.0)
out = output_path("figures/applications_fock_idler.pdf")
fig.savefig(out)
print("applications_fock_idler.pdf (settings " + " ".join(labels) + ")")
print("  (a) p_S published:", " ".join(f"{v:.3e}" for v in p0)); print("      pump re-tuned:", " ".join(f"{v:.3e}" for v in p0 * pump))
print("      damping optimum:", " ".join(f"{v:.3e}" for v in p1))
print(f"  (b) squeezing (dB), published {PUBLISHED_DB}; damping optimum:", " ".join(f"{v:.2f}" for v in sq)); print("      equal fidelity, eta = 0.95:", " ".join(f"{v:.2f}" for v in sq95))
print("  (c) gain, ideal detection:", " ".join(f"{ideal[k]['gain']:.4g}" for k in keys))
for eta in ("0.99", "0.95", "0.90"):
    print(f"      equal fidelity, eta = {eta}:", " ".join(f"{lossy[k][eta]['equal F']['gain']:.4g}" for k in keys))
allsq = [lossy[k][eta]["equal F"]["squeezing_dB"] for k in keys for eta in lossy[k]]
print(f"  equal-fidelity optima, all efficiencies: squeezing between {min(allsq):.2f} and {max(allsq):.2f} dB;"
      f" eta = 0.95: fidelity of the published source {min(lossy[k]['0.95']['F0'] for k in keys):.3f} to {max(lossy[k]['0.95']['F0'] for k in keys):.3f},"
      f" largest fidelity at the published p_S {min(lossy[k]['0.95']['equal p_S']['F'] for k in keys):.3f} to {max(lossy[k]['0.95']['equal p_S']['F'] for k in keys):.3f}")

# ---------------------------------------------------------------- iterated amplifier scheme; squeezing-limited sources
XI = 0.3541
def chain_ratio(R, xi=XI):
    a2 = (np.tanh(xi) / np.cosh(xi) ** (R - np.arange(1, R + 1))) ** 2
    return a2.sum() ** R / (math.factorial(R) * a2.prod())
Rs = np.arange(1, 9)
ratio = np.array([chain_ratio(R) for R in Rs]); equal = np.array([R ** R / math.factorial(R) for R in Rs])
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
ax = axes[0]
ax.plot(Rs, equal, 'k--', lw=1.0, marker='x', ms=4, label=r"equal couplings, $R^R/R!$")
ax.plot(Rs, ratio, '-', color='C0', lw=1.0, marker='o', ms=4.5, mfc='white', mec='C0', mew=0.9, label=rf"$\xi={XI}$")
sel = np.isin(Rs, (6, 7))
ax.plot(Rs[sel], ratio[sel], 'o', ms=4.5, color='C0', label="settings of the reference")
for R, v in zip(Rs[sel], ratio[sel]):
    ax.annotate(f"{v:.1f}", (R, v), textcoords="offset points", xytext=(-5, 4), ha='right', fontsize=7)
ax.set_yscale('log'); ax.set_xlabel(r"number of rounds $R$"); ax.set_ylabel(r"$p_S^{\rm single}/p_S^{\rm chain}$")
ax.legend(loc='upper left', frameon=False); ax.set_title("(a)", loc='left', pad=3)
ax = axes[1]
curves = load("applications_squeezing_limited.json")
styles = {"larsen 3,3,3": ('C0', '-', 'o', r"four-mode source, $(3,3,3)$"), "larsen 4,4,4": ('C1', '--', 's', r"four-mode source, $(4,4,4)$"),
          "larsen 3,3,5": ('C2', ':', '^', r"four-mode source, $(3,3,5)$"), "aghaee rad 2": ('C3', '-.', 'D', r"two-mode cell, $n=2$")}
for key, (col, ls, mk, lab) in styles.items():
    c = curves[key]
    b, g = np.array(c["bound_dB"]), np.array(c["gain"])
    ax.plot(b, g, color=col, ls=ls, lw=1.2, marker=mk, markevery=10, ms=3.8, mfc='white', mec=col, mew=0.9, label=lab)
ax.set_xlabel("squeezing bound (dB)"); ax.set_ylabel(r"gain $p_S^{\max}(\mu)\,/\,p_S$"); ax.set_xlim(5.5, 16.2); ax.set_ylim(0.95, 2.7)
ax.legend(loc='upper left', frameon=False); ax.set_title("(b)", loc='left', pad=3)
fig.tight_layout(pad=0.3, w_pad=1.5)
out = output_path("figures/applications_chain_bound.pdf")
fig.savefig(out)
print("applications_chain_bound.pdf")
print("  (a) R:", " ".join(str(R) for R in Rs)); print(f"      ratio for xi = {XI}:", " ".join(f"{v:.4g}" for v in ratio)); print("      R^R / R!:", " ".join(f"{v:.4g}" for v in equal))
for key in styles:
    c = curves[key]
    at = lambda d: c["gain"][int(np.argmin(np.abs(np.array(c["bound_dB"]) - d)))]
    print(f"  (b) {key}: design {c['design_dB']:.2f} dB, gain {c['gain'][0]:.3f} at the bound of the design, {at(12.0):.3f} at 12 dB,"
          f" {c['gain'][-1]:.3f} from {c['unbounded_dB']:.2f} dB")
