"""heuristic.pdf (Fig. S4, Sec. S4): how well the ideal-detection optimum for the non-integer pattern (n_j - d_j)/eta_j
does under detector loss and dark counts, compared with the ideal-detection optimum for the registered pattern n itself.
Data: detection_heuristic_m2_s31.jsonl (detection_heuristic.py 200 31), 200 random complex configurations with two heralding
modes, n_j in 1..5, one efficiency eta in {0.5, 0.7, 0.8, 0.9, 0.95} and one mean dark count d in {0, 1e-3, 1e-2} per
configuration, bounds of 6, 10, 15, 20 dB or none.  The reference is the largest p_S found by the grid search (maxfind2).
(a) without a bound: relative loss 1 - p_S / p_S^best of both dampings against the efficiency, one marker per configuration,
    medians as bars.
(b) median and largest relative loss over all configurations against the squeezing bound."""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from heralding_damping.data_io import read_jsonl, output_path, DATA
HERE = DATA
recs = read_jsonl(os.path.join(HERE, "detection_heuristic_m2_s31.jsonl"))
FLOOR = 1e-7                      # relative losses below this are drawn at the floor (smallest value in the data: 1e-9)
def rel(x):
    return np.maximum(-np.expm1(-np.asarray(x, float)), FLOOR)
def rows(dB):
    out = []
    for r in recs:
        row = next(x for x in r["rows"] if x["dB"] == dB)
        if row["best"] is not None:
            out.append((r["eta"], row["loss_detected"], row["loss_ideal"], row["n_max"]))
    return np.array(out)

plt.rcParams.update({'xtick.labelsize': 9, 'ytick.labelsize': 9, 'axes.labelsize': 10, 'axes.titlesize': 10, 'legend.fontsize': 8})
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0))
cH, cN = 'C0', 'C1'
# (a)
ax = axes[0]
R = rows(None)
etas = sorted(set(R[:, 0]))
rng = np.random.default_rng(0)
print("Fig. S4(a), no bound: relative loss of the heuristic and of the optimum for n, median / largest")
for i, eta in enumerate(etas):
    sel = R[:, 0] == eta
    for k, (col, off) in enumerate(((cH, -0.17), (cN, 0.17))):
        y = rel(R[sel, 1 + k])
        x = i + off + rng.uniform(-0.08, 0.08, size=y.size)
        ax.scatter(x, y, s=7, color=col, alpha=0.55, lw=0)
        ax.plot([i + off - 0.13, i + off + 0.13], [np.median(y)] * 2, color=col, lw=2.0)
    print(f"  eta = {eta}: {sel.sum()} configurations, heuristic {np.median(rel(R[sel,1])):.1e} / {rel(R[sel,1]).max():.1e},"
          f" optimum for n {np.median(rel(R[sel,2])):.1e} / {rel(R[sel,2]).max():.1e}")
print(f"  all: heuristic median {np.median(rel(R[:,1])):.1e}, largest {rel(R[:,1]).max():.2e}; optimum for n median {np.median(rel(R[:,2])):.2e}, largest {rel(R[:,2]).max():.2e}")
print(f"  configurations with several local maxima: {int(np.sum(R[:,3] > 1))}")
ax.set_xticks(range(len(etas))); ax.set_xticklabels([f"{e:g}" for e in etas])
ax.set_yscale('log'); ax.set_ylim(FLOOR * 0.6, 1)
ax.set_xlabel(r"detector efficiency $\eta$"); ax.set_ylabel(r"$1-p_S\,/\,p_S^{\mathrm{best}}$")
ax.set_title("(a) no bound", fontsize=10)
ax.legend(handles=[Line2D([0], [0], marker='o', ls='', color=cH, ms=4, label=r"heuristic, $(\boldsymbol{n}-\boldsymbol{d})/\eta$"),
                   Line2D([0], [0], marker='o', ls='', color=cN, ms=4, label=r"optimum for $\boldsymbol{n}$")],
          loc='upper right', frameon=False, handletextpad=0.3)
# (b)
ax = axes[1]
bounds = [6, 10, 15, 20, None]
xs = np.arange(len(bounds))
print("Fig. S4(b): median / largest relative loss over all configurations")
for k, col in ((0, cH), (1, cN)):
    med, mx = [], []
    for dB in bounds:
        y = rel(rows(dB)[:, 1 + k]); med.append(np.median(y)); mx.append(y.max())
    ax.plot(xs, med, color=col, lw=1.4, marker='o', ms=4)
    ax.plot(xs, mx, color=col, lw=1.0, ls='--', marker='^', ms=4)
    print("  " + ("heuristic" if k == 0 else "optimum for n") + ": " + ", ".join(f"{('none' if d is None else str(d)+' dB')} {a:.1e}/{b:.1e}" for d, a, b in zip(bounds, med, mx)))
ax.set_xticks(xs); ax.set_xticklabels([("none" if d is None else str(d)) for d in bounds])
ax.set_yscale('log'); ax.set_ylim(FLOOR * 0.6, 1)
ax.set_xlabel("squeezing bound (dB)"); ax.set_ylabel(r"$1-p_S\,/\,p_S^{\mathrm{best}}$")
ax.set_title("(b) all efficiencies", fontsize=10)
ax.legend(handles=[Line2D([0], [0], color='0.3', lw=1.4, marker='o', ms=4, label="median"),
                   Line2D([0], [0], color='0.3', lw=1.0, ls='--', marker='^', ms=4, label="largest")],
          loc='lower left', frameon=False)
fig.tight_layout(w_pad=0.8)
fig.savefig(output_path("figures/heuristic.pdf"))
print("written figures/heuristic.pdf")
