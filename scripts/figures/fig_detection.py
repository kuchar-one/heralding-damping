"""detection.pdf (Fig. 6, Sec. VI D), rate_fidelity.pdf (Fig. 7, Sec. VI E) and detection_etac.pdf (Fig. S3, Suppl. Sec. S4):
imperfect detection.
Fig. 6 (a)-(d) Detector loss, the symmetric source s1 = s2 = -0.5, nu12 = 5, pattern (4,4), bound 16 dB: ln p_S along the
    boundary of Omega_mu against theta_1 - theta_2 at four efficiencies, relative to its largest value; stars mark the
    local maxima and dotted lines the corners of Omega_mu (detection_profiles.json).
Fig. 7 Heralding probability against fidelity under loss for the best configuration with the pattern (3,3) of Fiurasek, Quantum Sci. Technol. 11,
    035074 (2026), efficiencies 0.9, 0.95, 0.99: infidelity 1 - F of the heralded state under loss against p_S under loss,
    along the damping line from the maximum of p_S (star); circles: largest p_S with F >= F0 for F0 = 0.9, 0.95, 0.99
    (detection_rate_fidelity.json).
Fig. S3 (a) Detector loss, permutation-symmetric sources s1 = s2 = s, nu12, pattern (n, n): the largest efficiency eta_c at
    which p_S has several local maxima, against the bound; markers at the right give the values without a bound
    (detection_etac.jsonl).
Fig. S3 (b) The same sources with n = 24: relative gain of p_S at the best local maximum over the best point on the
    symmetry axis, at the efficiencies 0.5 and 0.8 (detection_etac_gain_eta{0.5,0.8}.jsonl).
Fig. S3: each source (s, nu12) has its own color and marker, so that the figure does not rely on color alone; markers are
    filled on solid lines (n = 8, eta = 0.8) and open on dashed lines (n = 24, eta = 0.5)."""
import json, os, math, collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from heralding_damping.data_io import read_jsonl, output_path, DATA
plt.rcParams.update({'xtick.labelsize': 9, 'ytick.labelsize': 9, 'axes.labelsize': 10, 'axes.titlesize': 10, 'legend.fontsize': 8})
HERE = DATA

# Fig. 6: one row of four panels, full width
fig, axs = plt.subplots(1, 4, figsize=(9.0, 2.3))
P = json.load(open(os.path.join(HERE, "detection_profiles.json")))
u = np.array(P["u"])
ylims = {0.22: (-0.4, 0.03), 0.34: (-0.03, 0.0025), 0.365: (-0.0012, 0.0001), 0.38: (-0.02, 0.0015)}
labels = "abcd"
for i, pan in enumerate(P["panels"]):
    ax = axs[i]
    rel = np.array(pan["rel"])
    for c in P["corners"]:
        ax.axvline(c, color='0.6', ls=':', lw=0.9)
    ax.plot(u, rel, color='k', lw=1.2)
    for q in pan["maxima"]:
        ax.plot([q["u"]], [q["rel"]], marker='*', color='C3', ms=8, ls='none', zorder=5)
    ax.set_xlim(-3.2, 3.2); ax.set_ylim(*ylims[round(pan["eta"], 3)])
    ax.set_title(f"({labels[i]}) $\\eta={pan['eta']:g}$", fontsize=10)
    ax.ticklabel_format(axis='y', style='sci', scilimits=(-2, 2), useMathText=True)
    ax.yaxis.get_offset_text().set_fontsize(8)
    ax.set_xlabel(r"$\theta_1-\theta_2$ on the boundary")
    if i == 0:
        ax.set_ylabel(r"$\ln p_S-\ln p_S^{\mathrm{best}}$")
fig.tight_layout(w_pad=0.5)
fig.savefig(output_path("figures/detection.pdf"))
print("written figures/detection.pdf")
plt.close(fig)

# Fig. 7: rate against fidelity, one column
fig, ax = plt.subplots(1, 1, figsize=(3.4, 2.7))
D = json.load(open(os.path.join(HERE, "detection_rate_fidelity.json")))
for t, ls in zip(D["trade_off"], ('-', '--', ':')):
    p = np.array([c["p"] for c in t["curve"]]); F = np.array([c["F"] for c in t["curve"]])
    ax.loglog(p, 1 - F, color='k', ls=ls, lw=1.3, label=rf"$\eta={t['eta']:g}$")
    ax.plot([t["p_star"]], [1 - t["F_star"]], marker='*', color='C3', ms=8, ls='none')
    for fr in t["front"]:
        marked = {0.9: (0.9,), 0.95: (0.9, 0.95), 0.99: (0.98, 0.99)}[round(t["eta"], 2)]
        if any(abs(fr["F0"] - F0) < 1e-12 for F0 in marked):
            ax.plot([fr["p"]], [1 - fr["F"]], marker='o', mfc='white', mec='C0', mew=1.2, ms=5, ls='none')
for F0 in (0.9, 0.95, 0.98, 0.99):
    ax.axhline(1 - F0, color='0.85', lw=0.6, zorder=0)
ax.set_xlim(1e-12, 5e-2); ax.set_ylim(5e-4, 0.5)
ax.set_xlabel(r"heralding probability $p_S$"); ax.set_ylabel(r"$1-F$")
ax.legend(loc='lower right', fontsize=8, handlelength=2.2, frameon=False)
fig.tight_layout(pad=0.3)
fig.savefig(output_path("figures/rate_fidelity.pdf"))
print("written figures/rate_fidelity.pdf")
plt.close(fig)

# Fig. S3
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0))
sel = [((-0.8, 16.0), 'C3'), ((-0.5, 32.0), 'C2'), ((-0.8, 3.0), 'C0'), ((-0.3, 32.0), 'C4')]
smk = {(-0.8, 16.0): 'o', (-0.5, 32.0): 's', (-0.8, 3.0): '^', (-0.3, 32.0): 'D'}   # one marker per source
def smkw(src, col, isrc, filled, first, last):    # markers every 5 dB from first + isrc, up to last (dB), on curves over 1..30 dB
    return dict(marker=smk[src], markevery=list(range(first - 1 + isrc, last, 5)), ms=3.4, mec=col, mew=0.9,
                mfc=col if filled else 'white')
# (a)
ax = axes[0]
rows = read_jsonl(os.path.join(HERE, "detection_etac.jsonl"))
cells = collections.defaultdict(dict)
for r in rows:
    cells[(r["s"], r["nu"], r["n"])][r["dB"]] = r["eta_c"]
for isrc, ((sv, nu), col) in enumerate(sel):
    for n, ls, x0 in ((8, '-', 31.5), (24, '--', 33.2)):
        c = cells[(sv, nu, n)]
        dBs = np.arange(1, 31)
        y = np.array([np.nan if c.get(int(d)) is None else c.get(int(d)) for d in dBs])
        ax.plot(dBs, y, color=col, ls=ls, lw=1.2, **smkw((sv, nu), col, isrc, n == 8, 6 if n == 8 else 8, 28))
        u = c.get(None)
        if u is not None:
            ax.plot([x0 + 0.4 * isrc], [u], marker=smk[(sv, nu)], color=col, ms=4.5, mew=0.9, mfc='white' if n == 24 else col, clip_on=False, ls='none')
ax.set_xlim(1, 35.2); ax.set_ylim(0, 1.12); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xticks([5, 10, 15, 20, 25, 30])
ax.text(33.1, -0.035, r"$\infty$", ha='center', va='top', fontsize=10, transform=ax.get_xaxis_transform())
ax.axvline(30.7, color='0.8', lw=0.6)
ax.set_xlabel("squeezing bound (dB)"); ax.set_ylabel(r"$\eta_c$")
ax.set_title("(a) several maxima, pattern $(n,n)$", fontsize=10)
style = [Line2D([0], [0], color='0.3', ls='-', lw=1.2, marker='o', ms=3.4, mew=0.9, mfc='0.3', label=r'$n=8$'),
         Line2D([0], [0], color='0.3', ls='--', lw=1.2, marker='o', ms=3.4, mew=0.9, mfc='white', label=r'$n=24$')]
ax.legend(handles=style, loc='upper center', bbox_to_anchor=(0.45, 1.01), ncol=2, fontsize=8, handlelength=2.4, columnspacing=1.5, frameon=False)
# the colors and markers of the sources (s, nu12) are given by the legend of panel (b)

# (b)
ax = axes[1]
for eta, ls in (("0.8", '-'), ("0.5", '--')):
    recs = read_jsonl(os.path.join(HERE, f"detection_etac_gain_eta{eta}.jsonl"))
    by = {(r["s"], r["nu"], r["n"], r["dB"]): r for r in recs}
    for isrc, ((sv, nu), col) in enumerate(sel):
        dBs = np.arange(1, 31)
        g = []
        for d in dBs:
            r = by[(sv, nu, 24, int(d))]
            g.append(100 * (math.exp(r["lnp_best"] - r["lnp_axis"]) - 1) if r["n_max"] >= 2 else 0.0)
        kw = smkw((sv, nu), col, isrc, eta == "0.8", 7, 25)
        kw["markevery"] = [i for i in kw["markevery"] if g[i] > 0.5]       # no markers on the zero baseline
        ax.plot(dBs, g, color=col, ls=ls, lw=1.2, **kw)
ax.set_xlim(1, 30); ax.set_ylim(0, 160)
ax.set_xlabel("squeezing bound (dB)"); ax.set_ylabel("gain over symmetric damping (%)")
ax.set_title("(b) size of the effect, $n=24$", fontsize=10)
leg1 = ax.legend(handles=[Line2D([0], [0], color='0.3', ls='--', lw=1.2, marker='o', ms=3.4, mew=0.9, mfc='white', label=r'$\eta=0.5$'),
                          Line2D([0], [0], color='0.3', ls='-', lw=1.2, marker='o', ms=3.4, mew=0.9, mfc='0.3', label=r'$\eta=0.8$')],
                 loc='upper right', fontsize=8, handlelength=2.2, frameon=False)
ax.add_artist(leg1)
ax.legend(handles=[Line2D([0], [0], color=col, lw=1.6, marker=smk[(sv, nu)], ms=4, mew=0.9, mfc=col, label=f"$({sv},{nu:g})$") for (sv, nu), col in sel], loc='upper right',
          bbox_to_anchor=(1.0, 0.78), fontsize=8, handlelength=1.4, frameon=False, title=r'$(s,\nu_{12})$', title_fontsize=8)

fig.tight_layout(w_pad=0.6)
fig.savefig(output_path("figures/detection_etac.pdf"))
print("written figures/detection_etac.pdf")
