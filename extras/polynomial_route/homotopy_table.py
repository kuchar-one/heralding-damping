"""LaTeX table of the PHCpack runs (homotopy_random.jsonl; Table S7 of an earlier version, not in the arXiv version): per m, the number of paths
(mixed volume), isolated roots, distinct endpoints on the corank-two locus, unresolved endpoints, paths that PHCpack
counts as failures, and wall-clock time, as ranges over instances and runs."""
import json, os
import numpy as np
from heralding_damping.data_io import read_jsonl, write_json, output_path, REPO
S = os.path.join(REPO, "extras/polynomial_route")
R = read_jsonl(os.path.join(S, "homotopy_random.jsonl"))
def rng(v, fmt="{:d}"):
    v = list(v); lo, hi = min(v), max(v)
    return fmt.format(lo) if lo == hi else (fmt.format(lo) + "--" + fmt.format(hi))
lines = []; summary = {}
for m in sorted({r["m"] for r in R}):
    runs = [run for r in R if r["m"] == m for run in r["runs"]]
    dbl = [run for run in runs if run["flags"] in ("-b -0", "-b")]
    dd = [run for run in runs if run["flags"] == "-b2 -0"]
    mv = {run["mixed_volume"] for run in runs}
    phys = {len(run["physical_root_rel_distance_to_newton"]) for run in runs}
    dist = max(max(run["physical_root_rel_distance_to_newton"]) for run in runs)
    t = [run["wall_seconds"] for run in dbl]
    tt = "{:.1f}".format(np.median(t)) if max(t) >= 0.05 else "$<0.1$"
    fails = [run["phc_failures"] for run in runs]
    if dd:
        tt += " ({:.0f})".format(np.median([run["wall_seconds"] for run in dd]))
    inst = len({r["instance"] for r in R if r["m"] == m})
    lines.append(f"\t\t{m} & {'/'.join(str(x) for x in sorted(mv))} & {rng([run['isolated_roots'] for run in runs])} & "
                 f"{rng([run['corank2_points'] for run in runs])} & {rng([run['unresolved'] for run in runs])} & {rng(fails)} & {tt} \\\\")
    summary[m] = dict(instances=inst, runs=len(runs), mixed_volume=sorted(mv), isolated=[min(run['isolated_roots'] for run in runs), max(run['isolated_roots'] for run in runs)],
                      locus=[min(run['corank2_points'] for run in runs), max(run['corank2_points'] for run in runs)],
                      unresolved=[min(run['unresolved'] for run in runs), max(run['unresolved'] for run in runs)],
                      physical=sorted(phys), max_rel_dist=dist, time_double_median=float(np.median(t)),
                      time_dd_median=float(np.median([run["wall_seconds"] for run in dd])) if dd else None,
                      failures=[min(run['phc_failures'] for run in runs), max(run['phc_failures'] for run in runs)])
tex = r"""\begin{table}[t]
	\centering
	\caption{PHCpack runs for random configurations with complex control parameters drawn as in Table~\ref{tab:newton}, with $m$ heralding modes: three instances each for $m=2$, $3$ and $4$ and one for $m=5$. Each instance with $m\le4$ was solved with a fixed seed and with two random seeds, and for $m=4$ also in double-double precision. The instance with $m=5$ was solved once. Paths: the number of paths of the polyhedral homotopy, equal to the mixed volume, which is $2^mm!$ for these instances. The endpoints of all paths, including failed ones, are classified, so the columns do not add up to the number of paths. Corank two: endpoints at which $J$ has a two-dimensional kernel, merged when they agree to a relative tolerance of $10^{-3}$; for $m\ge4$ this locus is positive-dimensional, and the entry counts merged clusters of endpoints rather than roots. Isolated: distinct endpoints of the other paths that Newton's method refines to a regular root. Unresolved: the remaining finite endpoints, merged in the same way. Failed: paths that PHCpack counts as failures. Ranges are over instances and runs. Time: wall-clock time on one core in seconds, the median of the double-precision runs for $m\le4$ and the single run for $m=5$, with double-double precision in brackets. Every run found exactly one physical root.}
	\label{tab:roots}
	\small
	\setlength{\tabcolsep}{2pt}
	\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}ccccccc@{}}
		\toprule
		$m$ & paths & isolated & corank two & unresolved & failed & time (s) \\
		\midrule
""" + "\n".join(lines) + r"""
		\bottomrule
	\end{tabular*}
\end{table}
"""
open(output_path("extras/polynomial_route/homotopy_table.tex"), "w").write(tex)
write_json(summary, "extras/polynomial_route/homotopy_summary.json", indent=1)
print(tex); print(json.dumps(summary, indent=1))
