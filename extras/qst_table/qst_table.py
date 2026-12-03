"""Table of the 24 two-mode configurations (Table S8 of an earlier version, not in the arXiv version) of Fiurasek, Quantum Sci. Technol. 11, 035074
(2026), Table 1, with the optimal damping parameters X_j*, the maximal heralding probability p_S^max and the squeezing
of the most squeezed normal mode at the optimum, 10 log10[(1 + sigma_max)/(1 - sigma_max)] dB, from Newton's method.
p_S^max includes the exact weight W_n (weights.py).  The optimum is compared with the printed X_j (four decimals) and
p_S (six decimals) of that table.  Output: qst_table.tex and the rows on stdout (qst_table.log)."""
import math
import os
import numpy as np

from heralding_damping import eq2_matrix, maximize, damped_matrix, sigma_max, log_pS
from heralding_damping.capped_tools import dB_from_sigma
from heralding_damping.qst_configs import ROWS
from heralding_damping.weights import log_weight
from heralding_damping.data_io import output_path, REPO

def literal_rows():
    """The fields of every row of qst_configs.ROWS as printed in its source (and in Ref. QST), with j replaced by i."""
    src = open(os.path.join(REPO, "heralding_damping", "qst_configs.py")).read()
    rows = []
    for line in src[src.index("ROWS = ["):].splitlines()[1:]:
        line = line.strip()
        if not line.startswith("("):
            break
        rows.append([f.strip().replace("j", "i") for f in line.strip("(),").split(",")])
    assert len(rows) == len(ROWS)
    for lit, row in zip(rows, ROWS):
        assert all(abs(complex(f.replace("i", "j")) - complex(v)) < 1e-12 for f, v in zip(lit, row))
    return rows


def sci(p, digits=4):
    e = math.floor(math.log10(p))
    mant = p / 10 ** e
    return f"{mant:.{digits - 1}f}\\times10^{{{e}}}"


lines, worst_X, worst_p, rows = [], 0.0, 0.0, []
LIT = literal_rows()
for i, (n1, n2, nu, s1, s2, X1, X2, pS) in enumerate(ROWS):
    B = eq2_matrix([s1, s2], {(0, 1): nu})
    n = np.array([n1, n2], float)
    th, val, info = maximize(B, n)
    X = np.exp(th)
    lnp = log_weight(B, None, (n1, n2)) + log_pS(B, n, th)
    p = math.exp(lnp)
    sm = sigma_max(damped_matrix(B, th)[0])
    dB = dB_from_sigma(sm)
    dX = float(np.max(np.abs(X - [X1, X2])))
    dp = abs(p - pS)
    worst_X, worst_p = max(worst_X, dX), max(worst_p, dp)
    rows.append((i + 1, n1, n2, X, p, sm, dB, dX, dp, info["converged"]))
    lines.append(f"\t\t{i + 1} & $({n1},{n2})$ & ${LIT[i][2]}$ & ${LIT[i][3]}$ & ${LIT[i][4]}$ & "
                 f"{X[0]:.4f} & {X[1]:.4f} & ${sci(p)}$ & {dB:.2f} \\\\" + ("[2pt]" if (i + 1) % 6 == 0 and i < 23 else ""))
    print(f"{i + 1:2d} ({n1},{n2}) X* = {X[0]:.6f}, {X[1]:.6f}  p_S^max = {p:.6e}  sigma_max = {sm:.6f} ({dB:.3f} dB)  "
          f"|dX| = {dX:.1e}  |dp_S| = {dp:.1e}  converged = {info['converged']}")
print(f"largest deviation from the printed values: X_j {worst_X:.2e} (printed to 1e-4), p_S {worst_p:.2e} (printed to 1e-6)")
best33 = max((r for r in rows if (r[1], r[2]) == (3, 3)), key=lambda r: r[4])
print(f"largest p_S^max for (3,3): rows with p_S^max = {best33[4]:.6e}, first row {best33[0]}")
dBs = [r[6] for r in rows]
print(f"squeezing at the optima: {min(dBs):.2f} to {max(dBs):.2f} dB")

assert worst_X <= 1.5e-4 and worst_p <= 1.5e-6
tex = r"""\begin{table}[t]
	\centering
	\caption{The $24$ configurations with two heralding modes of Ref.~\QST, Table~1, in the form~\eqref{eq:B} with $s_0=0$ and without displacement. The patterns $(3,3)$ and $(4,2)$ herald $\ket{\psi_6}=(\ket0+\ket2+\ket4+\ket6)/2$, and the patterns $(4,3)$ and $(5,2)$ herald $\ket{\psi_7}=(\ket1+\ket3+\ket5+\ket7)/2$. The control parameters $\nu_{12}$, $s_1$ and $s_2$ are those printed in Ref.~\QST. The optimal damping parameters $X_j^\star$ and the maximal heralding probability $\pS^{\max}$ are from Newton's method and agree with the values printed in Ref.~\QST\ up to one unit in their last digit. Last column: squeezing of the most squeezed normal mode at the optimum, $10\log_{10}[(1+\smax)/(1-\smax)]$. Figure~\ref{fig:detection}(e) and Sec.~\ref{sec:fidelity} use row~3.}
	\label{tab:qstconfigs}
	\small
	\setlength{\tabcolsep}{2pt}
	\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}ccccccccc@{}}
		\toprule
		row & $\bs n$ & $\nu_{12}$ & $s_1$ & $s_2$ & $X_1^\star$ & $X_2^\star$ & $\pS^{\max}$ & dB \\
		\midrule
""" + "\n".join(lines) + r"""
		\bottomrule
	\end{tabular*}
\end{table}
"""
open(output_path("extras/qst_table/qst_table.tex"), "w").write(tex)
