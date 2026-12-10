"""bounded.pdf (Fig. 4, Sec. IV C) and bounded_random.pdf (Fig. S2, Sec. S3): the effect of a squeezing bound on ideal
detection, decibel by decibel.
bounded.pdf, one column: the configurations of Fiurasek, QST 11, 035074 (2026): p_S^max with the bound relative to the
    unbounded maximum on a linear scale; for (4,2), (4,3) and (5,2) two lines bound the range over the configurations,
    and the best (3,3) configuration is drawn thick (bounded_qst.jsonl).  Each pattern also has its own marker, so
    that the figure does not rely on color alone.
bounded_random.pdf, two panels:
(a) random sources (distribution of Table S1), complex B: median of the same ratio for m = 2, 3, 5, 8, 12
    (bounded_complex_m{m}.jsonl).  Each m has its own color and marker, in both panels.
(b) the fraction of degenerate optima, sigma_1 = sigma_2 = mu, for real and complex B (bounded_{kind}_m{m}.jsonl).
The effect of the bound under detector loss is in fig_detection.py (Figs. 6 and S3)."""
import json, os, glob, collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from heralding_damping.data_io import read_jsonl, output_path, DATA
HERE = DATA

# Fig. 4: one panel, one column
plt.rcParams.update({'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.labelsize': 9, 'legend.fontsize': 7})
fig, ax = plt.subplots(1, 1, figsize=(3.4, 2.55))
recs = read_jsonl(os.path.join(HERE, "bounded_qst.jsonl"))
cols = {(3, 3): 'C0', (4, 2): 'C1', (4, 3): 'C2', (5, 2): 'C3'}
marks = {(4, 2): ('o', (7.0, 11.0)), (4, 3): ('s', (8.0, 12.0)), (5, 2): ('^', (9.0, 13.0))}   # marker, at these bounds (dB)
two = [r for r in recs if r["name"].startswith("qst2_")]
from matplotlib.patches import Patch
handles = []
for n in ((4, 2), (4, 3), (5, 2)):   # range over the configurations of each pattern: two thin lines, light fill;
                                     # the (3,3) configurations lie within about the width of the thick line of the best one
    rs = [r for r in two if tuple(int(v) for v in r["n"]) == n]
    dB = np.array([b["dB"] for b in rs[0]["bounds"]])
    R_ = np.array([[b["lnp_ratio"] for b in r["bounds"]] for r in rs])
    ax.fill_between(dB, np.exp(R_.min(axis=0)), np.exp(R_.max(axis=0)), color=cols[n], alpha=0.12, lw=0)
    mk, at = marks[n]
    mkw = dict(marker=mk, markevery=[int(np.argmin(abs(dB - a))) for a in at], ms=3.6, mfc='white', mec=cols[n], mew=0.9)
    ax.plot(dB, np.exp(R_.min(axis=0)), color=cols[n], lw=1.0, **mkw); ax.plot(dB, np.exp(R_.max(axis=0)), color=cols[n], lw=1.0, **mkw)
    handles.append(Line2D([0], [0], color=cols[n], lw=1.0, marker=mk, ms=3.6, mfc='white', mec=cols[n], mew=0.9, label=f"$({n[0]},{n[1]})$"))
best = max((r for r in two if tuple(int(v) for v in r["n"]) == (3, 3)), key=lambda r: r["unbounded"]["lnp"])
dB = np.array([b["dB"] for b in best["bounds"]])
ax.plot(dB, np.exp([b["lnp_ratio"] for b in best["bounds"]]), color='C0', lw=2.0)
handles.append(Line2D([0], [0], color='C0', lw=2.0, label="$(3,3)$, best"))
rs33 = [r for r in two if tuple(int(v) for v in r["n"]) == (3, 3)]
R33 = np.exp(np.array([[b["lnp_ratio"] for b in r["bounds"]] for r in rs33]))
print(f"Fig. 4: pattern (3,3), {len(rs33)} configurations: largest spread of the ratio over the configurations {np.max(R33.max(axis=0) - R33.min(axis=0)):.3f}")
print(f"Fig. 4: best (3,3) configuration: {best['name']}")
for name, ls in (("qst3a_n1", '--'), ("qst3a_n5", ':')):
    r = next(x for x in recs if x["name"] == name)
    dB = np.array([b["dB"] for b in r["bounds"]]); ratio = np.exp([b["lnp_ratio"] for b in r["bounds"]])
    nn = int(r["n"][0])
    ax.plot(dB, ratio, color='k', lw=1.1, ls=ls)
    handles.append(Line2D([0], [0], color='k', lw=1.1, ls=ls, label=f"$({nn},{nn},{nn})$"))
for nn in ("n1", "n5"):                                   # the two three-mode parameter sets not drawn, relative to the drawn set qst3a
    shown = {b["dB"]: b["lnp_ratio"] for b in next(x for x in recs if x["name"] == f"qst3a_{nn}")["bounds"]}
    others = [{b["dB"]: b["lnp_ratio"] for b in x["bounds"]} for x in recs if x["name"] in (f"qst3b_{nn}", f"qst3c_{nn}")]
    dev = max(abs(c[d] - shown[d]) for c in others for d in shown if d in c and shown[d] > np.log(3e-4))
    print(f"Fig. 4: three-mode sets qst3b, qst3c, pattern {nn}: largest factor between their curves and the drawn curve qst3a (where it exceeds 3e-4) {np.exp(dev):.2f}")
# numbers quoted in Sec. IV A, Sec. IV C and Suppl. Sec. S3
drawn = two + [x for x in recs if x["name"] in ("qst3a_n1", "qst3a_n5")]
dBu = [x["unbounded"]["dB"] for x in drawn]
print(f"Fig. 4: squeezing at the unbounded optima of the {len(drawn)} drawn sources: {min(dBu):.2f} to {max(dBu):.2f} dB")
for d in (15, 10, 6):
    kept = [np.exp(next(b["lnp_ratio"] for b in x["bounds"] if b["dB"] == d)) for x in two]
    print(f"Fig. 4: {d} dB keeps {100 * min(kept):.2f} to {100 * max(kept):.2f} % of p_S^max for the {len(two)} sources with two heralding modes")
for nn in ("n5",):
    kept = [np.exp(next(b["lnp_ratio"] for b in x["bounds"] if b["dB"] == 10)) for x in recs if x["name"].endswith(nn) and x["name"].startswith("qst3")]
    print(f"Fig. 4: 10 dB keeps {100 * min(kept):.1f} to {100 * max(kept):.1f} % for the three-mode sources with the pattern (5,5,5)")
ax.axvline(10, color='0.55', ls=':', lw=0.9, zorder=0)    # 10 dB, the worked example of Sec. IV C
ax.set_xlim(2, 30); ax.set_ylim(0, 1.04)                  # linear scale, so the ranges quoted in Sec. IV C can be read off
ax.set_xlabel("squeezing bound (dB)"); ax.set_ylabel(r"$p_S^{\max}(\mu)\,/\,p_S^{\max}$")
ax.legend(handles=handles, loc='lower right', title="pattern", title_fontsize=7, ncol=1, handlelength=1.8)

fig.tight_layout(pad=0.3)
fig.savefig(output_path("figures/bounded.pdf"))
print("written figures/bounded.pdf")
plt.close(fig)

# Fig. S2: two panels
plt.rcParams.update({'xtick.labelsize': 9, 'ytick.labelsize': 9, 'axes.labelsize': 10, 'axes.titlesize': 10, 'legend.fontsize': 8})
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0))
# (a)
ax = axes[0]
cm = {2: 'C0', 3: 'C1', 5: 'C2', 8: 'C3', 12: 'C4'}
mm = {2: 'o', 3: 's', 5: '^', 8: 'D', 12: 'v'}   # markers, so that m is not told by color alone
def mkw(m, filled=True, start=1, last=20):   # every 5 dB from the bound start + (index of m), up to last dB
    return dict(marker=mm[m], markevery=list(range(start - 1 + [2, 3, 5, 8, 12].index(m), last, 5)), ms=3.4, mec=cm[m],
                mew=0.9, mfc=cm[m] if filled else 'white')
for m in (2, 3, 5, 8, 12):
    rr = read_jsonl(os.path.join(HERE, f"bounded_complex_m{m}.jsonl"))
    dBs = list(range(1, 31))
    med = [np.exp(np.median([next(b for b in r["bounds"] if b["dB"] == d)["lnp_ratio"] for r in rr])) for d in dBs]
    ax.semilogy(dBs, med, color=cm[m], lw=1.3, label=f"$m={m}$", **mkw(m))
ax.set_xlim(2, 30); ax.set_ylim(1e-25, 3)
ax.set_xlabel("squeezing bound (dB)"); ax.set_ylabel(r"median $p_S^{\max}(\mu)\,/\,p_S^{\max}$")
ax.set_title("(a) random sources", fontsize=10)
ax.legend(loc='lower right', ncol=1, fontsize=8, handlelength=1.6, frameon=False)

# (b)
ax = axes[1]
for kind, ls in (("real", '-'), ("complex", '--')):
    for m in (2, 3, 5, 8, 12):
        rr = read_jsonl(os.path.join(HERE, f"bounded_{kind}_m{m}.jsonl"))
        dBs = list(range(1, 31))
        frac = [np.mean([next(b for b in r["bounds"] if b["dB"] == d).get("degenerate", False) for r in rr]) for d in dBs]
        ax.plot(dBs, frac, color=cm[m], lw=1.2, ls=ls, **mkw(m, filled=(kind == "real"), start=2, last=22))
ax.set_xlim(1, 30); ax.set_ylim(0, 1)
ax.set_xlabel("squeezing bound (dB)"); ax.set_ylabel(r"fraction of degenerate optima")
ax.set_title("(b) degenerate optima", fontsize=10)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([0], [0], color='0.3', ls='-', lw=1.2, marker='o', ms=3.4, mfc='0.3', mec='0.3', mew=0.9, label='real $B$'),
                   Line2D([0], [0], color='0.3', ls='--', lw=1.2, marker='o', ms=3.4, mfc='white', mec='0.3', mew=0.9, label='complex $B$')],
          loc='upper right', fontsize=8, handlelength=2.2, frameon=False)

fig.tight_layout(w_pad=0.8)
fig.savefig(output_path("figures/bounded_random.pdf"))
print("written figures/bounded_random.pdf")
