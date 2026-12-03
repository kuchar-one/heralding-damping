"""LaTeX tables of the Supplemental Material from stored summaries (no new computation), in the order below.  In the
arXiv version (same captions and layout, without its vertical spacing commands):
tab:newton   Table S1, Newton steps for random sources (bench_newton.json);
tab:scans    Table S2, the searches for several local maxima with imperfect detection (detection_summary.json,
             detection_etac.jsonl).
Supporting tables that are not in the arXiv version, whose numbers the text quotes:
tab:rates          growth rates of ln(1/p_S^max(mu)) per detected photon (Suppl. Sec. S1, Decay under a bound): exact
                   rates of the families with closed forms and the fitted rates of random sources (trials_summary.json);
tab:newton-scale   Newton steps for scaled patterns with and without continuation (Suppl. Sec. S2; bench_newton.json);
tab:bounded-dB     the bounded benchmark at 6, 10 and 15 dB for the random ensembles (Suppl. Sec. S3;
                   bounded_summary.json).
Output: supplement_tables.tex (and the tables on stdout)."""
import json, os, math
import numpy as np
from heralding_damping.data_io import read_jsonl, output_path, DATA
S = DATA

def load(name):
    p = output_path("data/" + name)
    return json.load(open(p if os.path.exists(p) else os.path.join(S, name)))

def mu(dB):
    g = 10 ** (dB / 10)
    return (g - 1) / (g + 1)

tex = []

# ---------------------------------------------------------------- Table S1 (tab:newton): Newton steps for random sources
Bn = load("bench_newton.json")
T1 = sorted(Bn["table1"], key=lambda r: r["m"])
assert all(r["max_residual"] < 1e-12 for r in T1)          # all instances converged (Suppl. Sec. S2)
row = lambda label, cells: "\t\t" + label + " & " + " & ".join(cells) + r" \\"
tex.append(r"""\begin{table}[t]
	\centering
	\caption{Newton steps until $\lambda^2/2<10^{-12}$ for random sources: $s_j$ and $\nu_{jk}$ independent circularly symmetric complex Gaussian variables with $\langle\abs{s_j}^2\rangle=\langle\abs{\nu_{jk}}^2\rangle=1$, and $n_j$ drawn uniformly from $\{1,\dots,9\}$. There are $1000$ instances for each $m$ ($500$ for $m=30$ and $300$ for $m=50$). The random seeds are in Ref.~\cite{heraldingDampingRepository}. The last row gives the median squeezing of the most squeezed normal mode at the optimum.}
	\label{tab:newton}
	\small
	\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l""" + "c" * len(T1) + r"""@{}}
		\toprule
""" + "\n".join([row("$m$           ", [str(r["m"]) for r in T1]), "\t\t\\midrule",
                 row("median        ", [f"{r['median']:g}" for r in T1]),
                 row("99th percentile", [f"{r['p99']:.0f}" for r in T1]),
                 row("largest       ", [str(r["max"]) for r in T1]),
                 row("squeezing (dB)", [f"{r['squeezing_dB_median']:.1f}" for r in T1])]) + r"""
		\bottomrule
	\end{tabular*}
\end{table}
""")

# ---------------------------------------------------------------- S1 rates
T = load("trials_summary.json")
lines = []
dev = 0.0
for dB in (6, 8, 10, 12):
    d = T[str(dB)]; m_ = mu(dB); L = math.log(1 / m_)
    ex = dict(th=2 * L, sq=-math.log(2 * m_ ** 2 / (1 + m_)), mN=1 + 2 * L)
    fit = dict(th=d["rows"]["m1_s0.0"]["rate_logfit"], sq=d["rows"]["m1_s1.0"]["rate_logfit"], mN=d["rows"]["mN_nj1_s0"]["rate_logfit"])
    dev = max(dev, max(abs(ex[k] - fit[k]) for k in ex))
    lines.append(f"\t\t{dB} & {L:.3f} & {ex['th']:.3f} & {ex['sq']:.3f} & {ex['mN']:.3f} & "
                 f"{d['m2_min_logfit']:.2f}--{d['m2_max_logfit']:.2f} & {d['m3_min_logfit']:.2f}--{d['m3_max_logfit']:.2f} \\\\")
m2 = [v for k, v in T["10"]["rows"].items() if k.startswith("m2_")]; m3 = [v for k, v in T["10"]["rows"].items() if k.startswith("m3_")]
c2 = [v["c_logfit"] for dB in ("6", "8", "10", "12") for k, v in T[dB]["rows"].items() if k.startswith("m2_")]
c3 = [v["c_logfit"] for dB in ("6", "8", "10", "12") for k, v in T[dB]["rows"].items() if k.startswith("m3_")]
tex.append(r"""\begin{table}[t]
	\centering
	\caption{Growth rate of $\ln(1/\pS^{\max})$ per detected photon under a squeezing bound. Columns three to five: exact asymptotic rates for one heralding mode with $s_1=0$ (Fock states), $2\ln(1/\mu)$, and with $s_1=1$, $-\ln[2\mu^2/(1+\mu)]$, and for $n_j=1$ with $m=N$ and $s_j=\nu_{jk}=0$, $1+2\ln(1/\mu)$. Last two columns: range of the slope $a_1$ of least-squares fits $\ln(1/\pS^{\max})=a_0+a_1N+a_2\ln N$ over the largest half of the patterns $c\,\bs n$, $c=1,2,\dots$, for random configurations drawn as in Table~\ref{tab:newton}, """
           + f"{len(m2)} instances with $m=2$ and $N\\le{int(max(v['logfit_N_to'] for v in m2))}$ and {len(m3)} instances with $m=3$ and $N\\le{int(max(v['logfit_N_to'] for v in m3))}$."
           + f" The same fits reproduce the exact rates of columns three to five to within ${math.ceil(dev / 10 ** math.floor(math.log10(dev))):.0f}\\times10^{{{math.floor(math.log10(dev))}}}$."
           + r"""}
	\label{tab:rates}
	\small
	\setlength{\tabcolsep}{2pt}
	\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}ccccccc@{}}
		\toprule
		dB & $\ln(1/\mu)$ & $s_1=0$ & $s_1=1$ & $m=N$ & $m=2$ & $m=3$ \\
		\midrule
""" + "\n".join(lines) + r"""
		\bottomrule
	\end{tabular*}
\end{table}
""")
c_dev = max(abs(T[dB]["rows"][k]["c_logfit"] - c0) for dB in ("6", "8", "10", "12") for k, c0 in (("m1_s0.0", 0.0), ("m1_s1.0", 0.5), ("mN_nj1_s0", -0.5)))
s1_summary = dict(max_dev_exact_vs_fit=dev, max_dev_c_from_0_half_minus_half=c_dev, c_logfit_m2=[min(c2), max(c2)], c_logfit_m3=[min(c3), max(c3)])

# ---------------------------------------------------------------- S2 Newton, scaled patterns
sc = {(r["m"], r["scale"]): r for r in Bn["scale"]}
ms = sorted({r["m"] for r in Bn["scale"]}); scales = sorted({r["scale"] for r in Bn["scale"]})
lab = {1: "$1$", 10: "$10$", 100: "$10^2$", 1000: "$10^3$", 10000: "$10^4$"}
lines = []
for c in scales:
    cells = []
    for m in ms:
        r = sc[(m, c)]
        p, q = r["plain"], r["continuation"]
        fail = 50 - p["converged"]
        cells.append(f"{p['median']:g}/{p['max']}" + (f" ({fail})" if fail else ""))
        cells.append(f"{q['median']:g}/{q['max']}")
    lines.append(f"\t\t{lab[c]} & " + " & ".join(cells) + r" \\")
tex.append(r"""\begin{table*}[t]
	\centering
	\caption{Newton steps, median and largest, for the patterns $c\,\bs n$ of the first $50$ instances of Table~\ref{tab:newton} with $m$ heralding modes, from the default starting point. Plain: Newton's method with backtracking, stopped after $1000$ steps. In brackets, the number of instances that did not converge, that is, did not reach the stopping test, or reached it with a residual $\max_j\abs{\Ex{\nhat_j}-c\,n_j}$ above $10^{-8}c\max_jn_j$. Continuation: the continuation in the pattern of Sec.~\ref{sec:newton}, steps summed over all stages; every instance converged.}
	\label{tab:newton-scale}
	\small
	\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l""" + "cc" * len(ms) + r"""@{}}
		\toprule
		& """ + " & ".join(f"\\multicolumn{{2}}{{c}}{{$m={m}$}}" for m in ms) + r""" \\
		""" + "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(ms))) + r"""
		$c$ & """ + " & ".join(["plain & continuation"] * len(ms)) + r""" \\
		\midrule
""" + "\n".join(lines) + r"""
		\bottomrule
	\end{tabular*}
\end{table*}
""")

# ---------------------------------------------------------------- S3 bounded benchmark per dB
def pct(x):
    """Percentage rounded half up; values in (0, 0.5) and [99.5, 100) are shown as <1 and >99."""
    if 0 < x < 0.5:
        return "${<}1$"
    if 99.5 <= x < 100:
        return "${>}99$"
    return str(int(math.floor(x + 0.5 + 1e-9)))
Bs = load("bounded_summary.json")
sel = (6, 10, 15)
lines = []
for kind in ("complex", "real"):
    if kind == "real":
        lines.append("\t\t\\addlinespace[2pt]")
    for m in (2, 3, 5, 8, 12):
        e = Bs[f"{kind}_m{m}"]
        cells = [kind if m == 2 else "", str(m), str(e["N"]), f"{e['unbounded_dB_median']:.1f}"]
        for dB in sel:
            r = next(x for x in e["rows"] if x["dB"] == dB)
            ratio = r["ratio_median"]
            ex = int(math.floor(math.log10(ratio)))
            mant = ratio / 10 ** ex
            rs = f"{ratio:.2f}" if ex >= -1 else f"${mant:.1f}\\times10^{{{ex}}}$"
            cells += [pct(100 * r['active'] / r['N']), pct(100 * r['degenerate'] / r['N']), rs, pct(100 * r['mean_ratio_median'])]
        lines.append("\t\t" + " & ".join(cells) + r" \\")
tex.append(r"""\begin{table*}[t]
	\centering
	\caption{Bounded optima of the random configurations of Fig.~\ref{fig:bounded-random}, drawn as in Table~\ref{tab:newton} with complex control parameters, or with real control parameters drawn as standard Gaussian variables, at bounds of $6$, $10$ and $15$\,dB. Columns: number of instances; median squeezing of the most squeezed normal mode at the optimum without a bound; at each bound, the percentage of instances in which the bound is active, the percentage with a degenerate optimum ($\sigma_1-\sigma_2<10^{-6}$), the median of $\pS^{\max}(\mu)/\pS^{\max}$, and the median over instances of the median over heralding modes of $\Ex{\nhat_j}/n_j$ at the optimum, in percent. Percentages are rounded half up, and ${>}99$ means at least $99.5$ but less than $100$.}
	\label{tab:bounded-dB}
	\footnotesize
	\setlength{\tabcolsep}{2pt}
	\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llcc""" + "cccc" * len(sel) + r"""@{}}
		\toprule
		& & & & """ + " & ".join(f"\\multicolumn{{4}}{{c}}{{{dB}\\,dB}}" for dB in sel) + r""" \\
		""" + "".join(f"\\cmidrule(lr){{{5 + 4 * i}-{8 + 4 * i}}}" for i in range(len(sel))) + r"""
		$B$ & $m$ & inst. & dB & """ + " & ".join(["active & degen. & ratio & photons"] * len(sel)) + r""" \\
		\midrule
""" + "\n".join(lines) + r"""
		\bottomrule
	\end{tabular*}
\end{table*}
""")

# ---------------------------------------------------------------- S5 scans
D = load("detection_summary.json")
E = read_jsonl(os.path.join(S, "detection_etac.jsonl"))
n_etac_src = len({(r["s"], r["nu"], r["n"]) for r in E}); n_etac_eta = len(E[0]["grid"]); n_etac_b = len({r["dB"] for r in E})
rows = [
    (f"symmetric (incl.\\ Fig.~\\ref{{fig:etac}}), ${n_etac_src}$", f"${n_etac_eta}$ $\\eta$", n_etac_b, n_etac_src * n_etac_eta * n_etac_b, "Fig.~\\ref{fig:etac}"),
    ("symmetric, $540$", "$13$ $\\eta$", 31, D["symmetric"]["cases"], D["symmetric"]["multi"]),
    ("perturbed, $56$", "$7$ $\\eta$", 11, D["targeted"]["cases"], D["targeted"]["multi"]),
    ("random, $300$", "$5$ $\\eta$", 31, D["random_loss"]["cases"], D["random_loss"]["multi_cases"]),
    ("random, $300$", "$4$ $d$, $\\eta=1$", 31, D["random_dark"]["cases"], D["random_dark"]["multi_cases"]),
    ("Ref.~\\QST, $24$", "$22$ $\\eta$", 31, D["qst_loss"]["cases"], D["qst_loss"]["multi"]),
    ("Ref.~\\QST, $24$", "$3$ $\\eta$, $4$ $d$", 31, D["qst_dark"]["cases"], D["qst_dark"]["multi"]),
    ("Ref.~\\QST, $m=3$, $9$", "$5$ $\\eta$", 7, D["m3_qst"]["cases"], D["m3_qst"]["multi"]),
    ("random, $m=3$, $60$", "$3$ $\\eta$", 4, D["m3_random"]["cases"], D["m3_random"]["multi"]),
    ("heuristic, $200$", "$1$ $\\eta$, $1$ $d$", 5, 5 * D["heuristic"]["instances"], D["heuristic"]["multi"]),
]
# consistency of the counts with the grids
checks = [(540 * 13 * 31, D["symmetric"]["cases"]), (56 * 7 * 11, D["targeted"]["cases"]), (300 * 5 * 31, D["random_loss"]["cases"]),
          (300 * 4 * 31, D["random_dark"]["cases"]), (24 * 22 * 31, D["qst_loss"]["cases"]), (24 * 12 * 31, D["qst_dark"]["cases"]),
          (9 * 5 * 7, D["m3_qst"]["cases"]), (60 * 3 * 4, D["m3_random"]["cases"])]
assert all(a == b for a, b in checks), checks
fmt = lambda v: v if isinstance(v, str) else (f"${v:,}$".replace(",", "\\,") if v >= 10000 else f"${v}$")
lines = [f"\t\t{a} & {b} & ${c}$ & {fmt(d)} & {fmt(e)} \\\\" for a, b, c, d, e in rows]
tex.append(r"""\begin{table}[t]
	\centering
	\caption{Searches for several local maxima of $\pS$ with imperfect detection. Sources: number of source--pattern combinations, with two heralding modes unless stated. Detectors: number of settings, either efficiencies $\eta$ or mean dark counts $d$. Bounds: number of bound settings, including no bound. Last column: cases with several maxima.}
	\label{tab:scans}
	\small
	\setlength{\tabcolsep}{3pt}
	\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llcrr@{}}
		\toprule
		sources & detectors & bounds & cases & several \\
		\midrule
""" + "\n".join(lines) + r"""
		\bottomrule
	\end{tabular*}
\end{table}
""")
open(output_path("tables/supplement_tables.tex"), "w").write("\n".join(tex))
print("\n".join(tex))
print("S1:", json.dumps(s1_summary))
