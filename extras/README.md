# Extras: material not used by the arXiv version

The scripts and outputs in this folder belong to earlier versions of the paper or to side checks. The arXiv version
([arXiv:2611.36011](https://arxiv.org/abs/2611.36011)) does not quote their results, so they are kept here instead of
being deleted; only their docstrings and output paths were adapted, and `equality_figure/equality.pdf` was
regenerated from `fig_equality.py` (with Matplotlib's default style), because the stored copy differed from the
output of the script in its layout. They use the library like the scripts in `scripts/` and are run from the
repository root, e.g. `python extras/polynomial_route/algebra_factor.py`. Their outputs are written next to the
scripts in this folder. Neither `reproduce.sh` nor the smoke test runs them.

| folder | content | why it is here |
| --- | --- | --- |
| `polynomial_route/` | `algebra_factor.py`, `algebra_corank2.py` (Singular), `homotopy_reproducible.py`, `homotopy_detJ.py`, `homotopy_table.py` (PHCpack), `bench_homotopy.py` (helpers) and `fig_branches.py`, with their logs, data, `homotopy_table.tex` and `branches.pdf` | the polynomial route to the stationary points (Sec. S5, Table S7 and Fig. S4 of an earlier version); the arXiv version only describes the polynomial equations of Ref. [QST 11, 035074 (2026)] in Sec. III C and App. B and quotes no result of these computations |
| `equality_figure/` | `fig_equality.py`, `equality.pdf`, `fig_equality.log` | a figure of the equality-bound example; the arXiv version describes the example in Suppl. Sec. S3 without a figure, with the numbers of `scripts/bounded/bounded_equality.py` |
| `qst_table/` | `qst_table.py`, `qst_table.tex`, `qst_table.log` | the table of the 24 two-mode configurations of Fiurášek, Quantum Sci. Technol. 11, 035074 (2026) with their optimal damping (Table S8 of an earlier version); the arXiv version has no such table, and the check against the printed values is `scripts/checks/qst_verify.py` |
| `three_maxima/` | `detection_three_maxima.py`, `detection_three_maxima.json`, `detection_three_maxima.log` | heights of the three local maxima of the symmetric sources of Fig. S3 at efficiencies of at least 0.7, which the arXiv version does not quote |
