"""LaTeX table of eta_c for the symmetric sources of Fig. S3 (the table is not in the arXiv version, which plots the same
data in Fig. S3; the console output gives the numbers quoted in Suppl. Sec. S4) from detection_etac_summary.json (written by
detection_etac_summary.py), with the size of the several maxima from detection_etac_gain_eta{0.5,0.8}.jsonl (written by
detection_etac_gain.py): for each source and pattern, the largest relative gain of the best local maximum over the best
point on the symmetry axis over all bound settings, and the bound at which it occurs."""
import json, os, math
from heralding_damping.data_io import output_path, read_jsonl, write_json, DATA
S = DATA
src = output_path("data/detection_etac_summary.json")
rows = json.load(open(src if os.path.exists(src) else os.path.join(S, "detection_etac_summary.json")))

RECS = {}


def gains(eta):
    """(s, nu, n) -> (largest gain, bound in dB or None, several maxima at some bound)"""
    name = f"detection_etac_gain_eta{eta}.jsonl"
    fresh = output_path("data/" + name)
    recs = read_jsonl(fresh if os.path.exists(fresh) or os.path.exists(fresh + ".gz") else os.path.join(S, name))
    RECS[eta] = recs
    out = {}
    for r in recs:
        key = (r["s"], r["nu"], r["n"])
        g = math.exp(r["lnp_best"] - r["lnp_axis"]) - 1 if r["lnp_best"] is not None and r["lnp_axis"] is not None else 0.0
        best, dB, multi = out.get(key, (-1.0, None, False))
        if g > best:
            best, dB = g, r["dB"]
        out[key] = (best, dB, multi or r["n_max"] >= 2)
    return out

G = {eta: gains(eta) for eta in ("0.5", "0.8")}
f = lambda e: "--" if e is None else f"{e:.2f}"
def fg(key, eta):
    g, dB, multi = G[eta][key]
    if not multi:
        return "--"
    val = f"{100 * g:.0f}" if 100 * g >= 0.5 else "$<1$"
    return f"{val} ({'none' if dB is None else dB})"
lines = []
prev = None
summary = []
for r in rows:
    key = (r["s"], r["nu"], r["n"])
    lead = f"${r['s']:g}$ & ${r['nu']:g}$" if key[:2] != prev else " & "
    if key[:2] != prev and prev is not None:
        lines.append("\t\t\\addlinespace[2pt]")
    prev = key[:2]
    e = {int(k): v for k, v in r["eta_c"].items()}
    sq = "--" if r["dB_at_maxima_inf"] is None else f"{r['dB_at_maxima_inf']:.1f}"
    lines.append(f"\t\t{lead} & {r['n']} & {f(r['eta_c_inf'])} & {sq} & {r['onset_dB']} & {f(e[6])} & {f(e[10])} & {f(e[15])} & {f(e[20])} & "
                 f"{f(r['peak_eta_c'])} ({r['peak_dB']}) & {fg(key, '0.5')} & {fg(key, '0.8')} \\\\")
    summary.append(dict(s=r["s"], nu=r["nu"], n=r["n"], **{f"gain_eta{eta}": G[eta][key][0] for eta in G},
                        **{f"gain_dB_eta{eta}": G[eta][key][1] for eta in G}, **{f"multi_eta{eta}": G[eta][key][2] for eta in G}))
body = "\n".join(lines)
tex = r"""\begin{table*}[t]
	\centering
	\caption{Largest efficiency $\eta_c$ at which $\pS$ has several local maxima, for the symmetric sources $s_1=s_2=s$ with coupling $\nu_{12}$ and the pattern $(n,n)$, and the size of the effect. Columns: $\eta_c$ without a bound, and dB, the squeezing of the most squeezed normal mode at the local maxima found at the largest sampled efficiency with several maxima, the smaller value if the maxima differ; onset, the smallest bound with several maxima; $\eta_c$ at bounds of $6$, $10$, $15$ and $20$\,dB; largest, the largest $\eta_c$ over the bounds $1,2,\dots,30$\,dB, with that bound in brackets. A dash means a single maximum for all efficiencies from $0.02$ to $0.98$. At every bound, the sampled efficiencies with several maxima form an interval that begins at the smallest grid value, $0.02$. Gain: at the efficiencies $0.5$ and $0.8$, the largest relative increase of $\pS$ at the best local maximum over the best point on the symmetry axis, in percent, over all bound settings, with that bound in brackets; a dash means a single maximum at every bound setting.}
	\label{tab:etac}
	\small
	\setlength{\tabcolsep}{4pt}
	\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}rrrcccccccccc@{}}
		\toprule
		& & & \multicolumn{2}{c}{no bound} & & \multicolumn{4}{c}{$\eta_c$ at bound (dB)} & & \multicolumn{2}{c}{gain (\%)} \\
		\cmidrule(lr){4-5}\cmidrule(lr){7-10}\cmidrule(lr){12-13}
		$s$ & $\nu_{12}$ & $n$ & $\eta_c$ & dB & onset & $6$ & $10$ & $15$ & $20$ & largest & $\eta=0.5$ & $\eta=0.8$ \\
		\midrule
""" + body + r"""
		\bottomrule
	\end{tabular*}
\end{table*}
"""
open(output_path("tables/detection_etac_table.tex"), "w").write(tex)
g08 = max(summary, key=lambda x: x["gain_eta0.8"]); g05 = max(summary, key=lambda x: x["gain_eta0.5"])
write_json(dict(rows=summary, largest_gain_eta0p8=dict(g08), largest_gain_eta0p5=dict(g05)), "data/detection_etac_table.json", indent=1)
print(tex)
def p_best(eta, g):
    """p_S at the best local maximum in the record of the largest gain (quoted with the gain in Suppl. Sec. S4)."""
    r = next(r for r in RECS[eta] if (r["s"], r["nu"], r["n"], r["dB"]) == (g["s"], g["nu"], g["n"], g[f"gain_dB_eta{eta}"]))
    return math.exp(r["lnp_best"])
print(f"largest gain at eta = 0.8: {100 * g08['gain_eta0.8']:.1f} % (s = {g08['s']}, nu = {g08['nu']}, n = {g08['n']}, {g08['gain_dB_eta0.8']} dB), p_S = {p_best('0.8', g08):.2e}")
print(f"largest gain at eta = 0.5: {100 * g05['gain_eta0.5']:.1f} % (s = {g05['s']}, nu = {g05['nu']}, n = {g05['n']}, {g05['gain_dB_eta0.5']} dB), p_S = {p_best('0.5', g05):.2e}")

# Location and size of the several maxima at the largest sampled efficiency with several maxima ("at_top" records of
# detection_etac.jsonl), quoted in Suppl. Sec. S4: at the bound with the largest eta_c (the smallest such bound if several),
# and over all bounds.
import collections
E = read_jsonl(os.path.join(S, "detection_etac.jsonl"))       # the stored scan, as in detection_etac_summary.py
cells = collections.defaultdict(dict)
for r in E:
    cells[(r["s"], r["nu"], r["n"])][r["dB"]] = r
def gain_at_top(r):
    t = r.get("at_top")
    if not t or t["n_max"] < 2:
        return None
    best = max(t["maxima"], key=lambda m: m["lnp"])
    return math.exp(best["lnp"] - t["axis_max"]) - 1, t, best
peak_rows, all_rows = [], []
for key, c in sorted(cells.items()):
    ec = lambda d: None if c[d]["eta_c"] is None else (0.98 if isinstance(c[d]["eta_c"], str) else c[d]["eta_c"])
    bounded = [(d, ec(d)) for d in range(1, 31) if d in c]
    pk = max(bounded, key=lambda t: -1 if t[1] is None else t[1])[0]
    for d, r in c.items():
        g = gain_at_top(r)
        if g is None:
            continue
        all_rows.append((g[0], key, d, g[1]["eta"], set(m["kind"] for m in g[1]["maxima"])))
        if d == pk:
            peak_rows.append((g[0], key, d, g[1]["eta"], set(m["kind"] for m in g[1]["maxima"]), g[2]["corner"]))
gp = max(peak_rows, key=lambda x: x[0]); ga = max(all_rows, key=lambda x: x[0])
on_boundary = sum(x[4] == {"boundary"} for x in peak_rows)
corner = sum(x[5] for x in peak_rows)
print(f"at the bound with the largest eta_c, at the largest sampled efficiency with several maxima: all maxima on the boundary "
      f"for {on_boundary} of {len(peak_rows)} source-pattern combinations, the best maximum at a corner for {corner} and on a smooth "
      f"part of the boundary for {len(peak_rows) - corner}; largest gain over the best point on the axis {100 * gp[0]:.1f} % "
      f"(s = {gp[1][0]}, nu = {gp[1][1]}, n = {gp[1][2]}, {gp[2]} dB, eta = {gp[3]})")
print(f"over all bound settings, at the largest sampled efficiency with several maxima: largest gain {100 * ga[0]:.1f} % "
      f"(s = {ga[1][0]}, nu = {ga[1][1]}, n = {ga[1][2]}, {'no bound' if ga[2] is None else str(ga[2]) + ' dB'}, eta = {ga[3]}); "
      f"cells with interior maxima {sum('interior' in x[4] for x in all_rows)} of {len(all_rows)}")
top = max(rows, key=lambda r: r["peak_eta_c"])
above = sorted(int(k) for k, v in top["eta_c"].items() if v is not None and v > 0.9)
print(f"highest threshold: eta_c = {top['peak_eta_c']:.4f} (s = {top['s']}, nu = {top['nu']}, n = {top['n']}, {top['peak_dB']} dB); "
      f"eta_c > 0.90 at the bounds {above} dB")
