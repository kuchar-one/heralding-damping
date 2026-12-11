# heralding-damping

Code and data for

> V. Kuchař and J. Fiurášek, *Efficient maximization of the heralding probability of non-Gaussian state preparation*,
> [arXiv:2611.36011](https://arxiv.org/abs/2611.36011) (2026).

Every figure, table and number of the paper that comes from a computation can be regenerated from this repository.
The outputs of all computations (data, logs, LaTeX tables and figures) are stored, so the figures and the summary
numbers can be checked within minutes, and every data file can be recomputed from the scripts.

## Citation

If you use the code or the data, please cite the paper:

```bibtex
@misc{kuchar2026efficient,
  author        = {Kucha{\v r}, Vojt{\v e}ch and Fiur{\'a}{\v s}ek, Jarom{\'\i}r},
  title         = {Efficient maximization of the heralding probability of non-{Gaussian} state preparation},
  year          = {2026},
  eprint        = {2611.36011},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  url           = {https://arxiv.org/abs/2611.36011}
}
```

The same information is in `CITATION.cff`.

## Installation

Python 3.10 or newer (tested with Python 3.11) with NumPy, SciPy, SymPy, mpmath, Matplotlib and Numba:

```sh
git clone https://github.com/kuchar-one/heralding-damping.git
cd heralding-damping
python -m pip install -r requirements.txt   # the versions with which the stored outputs were checked
python -m pip install -e .                  # the library heralding_damping, used by every script
```

`requirements.txt` pins the tested versions (numpy 2.4.4, scipy 1.17.1, sympy 1.14.0, mpmath 1.3.0, matplotlib 3.10.9,
numba 0.67.0); `pip install -e .` alone accepts any recent versions. Install with `-e`: the scripts find `data/`
through the location of the package. `pdflatex` (with TikZ and the `standalone` class) is needed only to rebuild
Fig. 1 from `figures/schematic.tex`. The material in `extras/` additionally uses PHCpack 2.4 (`phc`) and Singular 4.3.
The figures use Matplotlib's default style; a `matplotlibrc` of your own changes their look, not their content.

## Quick start

```python
import numpy as np
from heralding_damping import eq2_matrix, maximize, maximize_capped, damped_matrix, mean_photon_numbers

# the source of Fig. 3: B_00 = 0, B_0j = 1, s_1 = 2/5, s_2 = -3/10, nu_12 = 3/5, pattern (1, 1)
B = eq2_matrix([0.4, -0.3], {(0, 1): 0.6})
theta, log_p, info = maximize(B, [1, 1])          # Newton's method with continuation in the pattern
print(np.exp(theta))                               # X* = (0.2627, 0.3158), Fig. 3
print(mean_photon_numbers(damped_matrix(B, theta)[0])[1:])   # <n_j> = n_j at the optimum (mean matching)

mu = (10 - 1) / (10 + 1)                           # a squeezing bound of 10 dB, sigma_max(A) <= mu
theta_mu, info_mu = maximize_capped(B, np.array([3.0, 2.0]), mu)   # barrier method
```

All scripts are run from the repository root, in the form

```sh
python scripts/<group>/<script>.py [arguments]
```

| command | what it does | time |
| --- | --- | --- |
| `python -m pytest` | fast tests of the library (identities, derivatives, concavity, uniqueness, bounded optima, imperfect detection, several signal modes) | 20 s |
| `sh make_figures.sh` | regenerates Figs. 2–7 and S1–S4 and the two figures of the applications to published schemes in `figures/` from the stored data, and Fig. 1 if `pdflatex` is installed | 1.5 min |
| `python scripts/checks/smoke_test.py` (or `sh reproduce.sh --quick`, or `python -m pytest -m slow`) | partial reruns of every scan compared record by record with the stored data, and every summary, table and figure script compared with the stored outputs | 6 min |
| `python scripts/checks/verify.py` | brute-force Fock-space and finite-difference checks of the identities of the paper | 3 min |
| `sh reproduce.sh` | recomputes every data file, log, table and figure | 13 h |

Times are wall-clock times of single-threaded runs on an Intel Xeon processor at 2.10 GHz (four runs in parallel on
four cores); the times of the longest scans are from the stored records.

## The problem in one paragraph

A pure Gaussian state of $m+1$ modes, $|\tilde G_{A,\boldsymbol\beta}\rangle=\exp(\tfrac12\sum_{jk}\hat a_j^\dagger A_{jk}\hat a_k^\dagger+\sum_j\beta_j\hat a_j^\dagger)|0\rangle$ (unnormalized),
is measured on its $m$ heralding modes, and the photon-number pattern $\mathbf n=(n_1,\dots,n_m)$ heralds a state of
the signal mode 0. For $A=\Lambda B\Lambda$ with $B_{00}=0$, $B_{0j}=1$, $B_{jj}=s_j$, $B_{jk}=\nu_{jk}$
(the form (7) of the paper, from Fiurášek, Quantum Sci. Technol. 11, 035074 (2026); `eq2_matrix` in the code) and
$\Lambda=\mathrm{diag}(1,e^{\theta_1/2},\dots,e^{\theta_m/2})$, $\theta_j=\ln X_j$ and $\boldsymbol\beta=\Lambda\mathbf b$ (`b0` in the code),
the damping $\boldsymbol\theta$ leaves the heralded state unchanged. The herald statistics form an exponential family, so with ideal detection
$\ln p_S(\boldsymbol\theta)=\ln W_{\mathbf n}+\mathbf n\cdot\boldsymbol\theta-\ln\langle\tilde G_{A,\boldsymbol\beta}|\tilde G_{A,\boldsymbol\beta}\rangle$ is
strictly concave on $\Omega=\{\boldsymbol\theta:\sigma_{\max}(A)<1\}$, with gradient $\mathbf n-\langle\hat{\mathbf n}\rangle$
and Hessian $-\Sigma$. In the code, `log_pS` omits the constant $\ln W_{\mathbf n}$ unless stated otherwise.

## Repository layout

```
heralding_damping/   the library (pip install -e .)
scripts/
  checks/            verify.py (identities against Fock space), smoke_test.py, displacement_checks.py, qst_verify.py
  ideal/             ideal detection and Newton's method (Sec. III, Suppl. Secs. S2, S6, Table S1)
  bounded/           bounded squeezing (Sec. IV, App. C, Suppl. Sec. S3)
  scaling/           photon-number scaling (Sec. V, App. D, Suppl. Sec. S1)
  detection/         imperfect detection (Sec. VI, App. E, Suppl. Sec. S4, Table S2)
  signal/            several signal modes (Suppl. Sec. S5, Table S3)
  applications/      published schemes: reproduced probabilities and their damping optima (not in arXiv v1, see below)
  figures/           one script per figure (or pair of figures)
  tables/            the LaTeX tables of the Supplemental Material
data/                stored outputs of the computations: JSON, and JSON lines compressed as .jsonl.gz
logs/                console output of the scripts whose printed output is a result
tables/              LaTeX tables written by the scripts
figures/             the figures of the paper (PDF) and the TikZ source of Fig. 1
tests/               pytest tests (fast) and the smoke test (marked slow)
extras/              material that the arXiv version does not use (see extras/README.md)
reproduce.sh         recomputes everything (13 h); make_figures.sh regenerates the figures (1.5 min)
```

A scan writes `data/name.jsonl`, one JSON record per line; the stored copy is `data/name.jsonl.gz`. The summary and
figure scripts read the uncompressed file if it exists (for example after a rerun) and the compressed copy otherwise.
Scans append to their output and skip the records already present, so an interrupted run can be restarted. Two
environment variables, used by the smoke test, redirect and shorten the computations: `HD_OUTDIR` writes all outputs
to `$HD_OUTDIR/data/`, `$HD_OUTDIR/tables/` and `$HD_OUTDIR/figures/` instead of the repository, and `HD_LIMIT=k`
restricts every scan to its first `k` items. All random instances are seeded.

## Library

| module | contents |
| --- | --- |
| `heralding_damping` (`core.py`) | closed forms in θ: `eq2_matrix` (the matrix B), `damped_matrix`, `log_norm`, `mean_photon_numbers`, `photon_covariance`, `log_pS`, `gradient`, `hessian`; solvers `newton`, `maximize` (Newton's method with continuation, the default) and `maximize_capped` (barrier method for σ_max ≤ μ) |
| `herald_statistics` | herald statistics with detector loss and dark counts from the generating function (pure NumPy reference implementation) |
| `lossy_nb` | the same statistics, compiled with Numba, for two and three heralding modes, with the exact gradient and Hessian of ln p_S (Louis identity, Eq. (24)) and vectorized grid evaluation |
| `maxfind2`, `maxfind3` | all local maxima of ln p_S on Ω or Ω_μ for two and three heralding modes: dense grid, refinement with exact derivatives, classification by first- and second-order conditions |
| `detection_common` | dB conversion, singular values, the wrapper `analyze` used by all detection scans, symmetry-axis saddle test (exact Hessian in the interior, second difference along the boundary), resumable JSON-lines output |
| `fidelity_tools` | amplitudes of the damped two-mode source by recursion and the fidelity of the heralded state registered by lossy detectors with the state heralded by ideal detection |
| `capped_tools` | Takagi vectors of degenerate singular values, KKT fits, random instances |
| `qst_configs` | the 24 two-mode configurations of Fiurášek (2026), Table 1 |
| `weights` | exact weights W_n of Eq. (8), the squared Fock amplitudes of the reference source summed over the signal photon number, from the Taylor coefficients of the exponent |
| `multisignal` | several signal modes (Suppl. Sec. S5): moments, Newton's method and the herald statistics with lossy detectors for S signal modes, used by `scripts/signal/` |
| `applications` | helpers of `scripts/applications/`: sources given as circuits (symplectic matrices to the matrix A), exact heralding probabilities and heralded states, the damping optimum with and without a squeezing bound, and the heralded state registered by lossy detectors (`LossyHerald`: probability and fidelity for any damping from one amplitude tensor) |
| `fock` | brute-force Fock amplitudes on a truncated Fock grid (the reference of `scripts/checks/verify.py` and of the tests) |
| `data_io` | reading and writing outputs, `HD_OUTDIR` and `HD_LIMIT` |

In `newton`, a run whose line search accepts no step length stops, and it counts as converged if λ²/2 < 10⁻⁸.

## Tests

`python -m pytest` runs the fast tests in `tests/` (about 20 seconds): the closed forms against a brute-force
Fock-space construction, the gradient and Hessian against finite differences (with and without displacement), strict
concavity of ln p_S and convexity of Ω and Ω_μ, uniqueness of the maximum and mean matching from many starting
points, the closed forms for one heralding mode, the continuation for large patterns, the 24 configurations of
Fiurášek (2026), the barrier method against SLSQP and the KKT condition, the compiled evaluator for imperfect
detection against the NumPy reference and finite differences, the moments, the lossy herald statistics and the
uniqueness of the optimum for several signal modes, and the published schemes of `scripts/applications/` (the circuit
matrices against closed forms, the reproduced probabilities, the gains, and the lossy-detector model against sums over
the arriving photon numbers). `python -m pytest -m slow` runs the smoke test. The
fast tests run on every push (`.github/workflows/tests.yml`).

The smoke test allows for the round-off differences between machines and linear-algebra libraries. Rerun records
are compared with the stored ones within 10⁻⁶ (relative, and absolute for numbers below one). Logs are compared
number by number: the text must agree, the numbers must agree within a relative 10⁻⁶ after allowing for the rounding
to the printed digits (a value on a rounding boundary can print with a last digit one apart on another machine),
integers such as step counts must agree exactly, and numbers below 10⁻⁶ in absolute value (residuals and deviations
from closed forms, which are round-off) are not compared.

## Where each result of the paper comes from

Numbering follows arXiv:2611.36011; Secs., Figs. and Tables with the prefix S are in its Supplemental Material.
Paths of scripts are relative to `scripts/`, of outputs to the repository root. Times are those of the machine above.

### Figures

| figure | script | output | data read | time |
| --- | --- | --- | --- | --- |
| Fig. 1 (scheme) | `figures/schematic.tex` (TikZ, `pdflatex schematic.tex` in `figures/`) | `figures/schematic.pdf` | – | 1 s |
| Fig. 2 (exponential tilting) | `figures/fig_tilting.py` | `figures/tilting.pdf`, `logs/fig_tilting.log` (the values of the caption) | – | 2 s |
| Fig. 3 (landscape, Newton flow) | `figures/fig_landscape.py` | `figures/landscape.pdf`, `logs/fig_landscape.log` (X* of the caption, Newton steps from the same starts, the corner of Ω, the range of the smallest eigenvalue of Σ) | – | 20 s |
| Fig. 4 (effect of a bound, Fiurášek (2026) sources) | `figures/fig_bounded.py` | `figures/bounded.pdf`, `logs/fig_bounded.log` (the spread 0.015 of the caption and the numbers of Secs. IV A, IV C and S3) | `data/bounded_qst.jsonl.gz` | 2 s |
| Fig. 5 (scaling with n) | `figures/fig_scaling.py` | `figures/scaling.pdf`, `logs/fig_scaling.log` (ratios to the estimate (22), singular values and eigenvalues of Σ* behind Sec. V A) | – | 30 s |
| Fig. 6 (several maxima under loss) | `figures/fig_detection.py` | `figures/detection.pdf` | `data/detection_profiles.json` from `detection/detection_profiles.py` | 2 s |
| Fig. 7 (rate against fidelity) | `figures/fig_detection.py` | `figures/rate_fidelity.pdf` | `data/detection_rate_fidelity.json` from `detection/detection_rate_fidelity.py` | 2 s |
| Fig. S1 (one heralding mode) | `figures/fig_shapes.py` | `figures/shapes.pdf`, `logs/fig_shapes.log` (Σ*, γ₁, γ₂ of the panels) | – | 30 s |
| Fig. S2 (effect of a bound, random sources) | `figures/fig_bounded.py` | `figures/bounded_random.pdf` | `data/bounded_{complex,real}_m{2,3,5,8,12}.jsonl.gz` | 2 s |
| Fig. S3 (η_c against the bound, gain) | `figures/fig_detection.py` | `figures/detection_etac.pdf` | `data/detection_etac_summary.json`, `data/detection_etac_gain_eta{0.5,0.8}.jsonl.gz` | 2 s |
| Fig. S4 (starting point under imperfect detection) | `figures/fig_heuristic.py` | `figures/heuristic.pdf`, `logs/fig_heuristic.log` | `data/detection_heuristic_m2_s31.jsonl.gz` | 2 s |

### Tables

| table | source | time |
| --- | --- | --- |
| Table I (glossary, App. A) | no computation | – |
| Table S1 (Newton steps, squeezing at the optimum) | `ideal/bench_newton.py` → `data/bench_newton.json`, `logs/bench_newton.log`; typeset by `tables/supplement_tables.py` → `tables/supplement_tables.tex` (`tab:newton`) | 40 min |
| Table S2 (searches for several maxima) | the scans of Suppl. Sec. S4 (below), counted by `detection/detection_summary.py` → `data/detection_summary.json`; typeset by `tables/supplement_tables.py` → `tables/supplement_tables.tex` (`tab:scans`) | 1 min |
| Table S3 (several signal modes) | no computation; the numerical checks of its rows for S = 2 and 3 are in `signal/` (Suppl. Sec. S5, below) | – |

`tables/supplement_tables.tex` also contains three tables that are not in the arXiv version but hold numbers that its
text quotes: `tab:rates` (Suppl. Sec. S1), `tab:newton-scale` (Suppl. Sec. S2) and `tab:bounded-dB` (Suppl. Sec. S3).
`tables/detection_etac_table.tex` tabulates the data of Fig. S3 (not in the arXiv version either).

### Numbers in the text

| where | result | script | output | time |
| --- | --- | --- | --- | --- |
| Fig. 2 caption | ⟨n⟩ = 0.19 at X = 0.16, p_S = 8.8×10⁻⁵ and 0.067, gain 7.6×10² = exp KL | `figures/fig_tilting.py` | `logs/fig_tilting.log` | 2 s |
| Fig. 3 caption | X* = (0.2627, 0.3158) | `figures/fig_landscape.py` | `logs/fig_landscape.log` | 20 s |
| Sec. III C, Suppl. Sec. S2, Table S1 | median 6 to 10 Newton steps for m ≤ 50; all instances converged; mean photon numbers within 10⁻¹² of the pattern | `ideal/bench_newton.py`, `ideal/bench_newton_residual.py` | `data/bench_newton.json`, `logs/bench_newton.log`, `data/bench_newton_residual.json`, `logs/bench_newton_residual.log` | 40 min, 1.5 min |
| Sec. III C, Suppl. Sec. S2 | times of one optimization: 1.8 ms (m = 1), 23 ms (m = 50), 122 ms (m = 100) | `ideal/bench_newton_timing.py` (run on an idle machine; machine dependent) | `data/bench_newton_timing.json`, `logs/bench_newton_timing.log` | 4 min |
| Sec. III C, Suppl. Sec. S2 | continuation: at most 51 steps for patterns up to 9×10⁴ photons per mode; without it up to several hundred steps for m ≥ 8 and no convergence within 1000 steps for some m = 20 and 50 | `ideal/bench_newton.py` (`scale`), table `tab:newton-scale` of `tables/supplement_tables.tex`; the factor 4: `ideal/continuation_factor.py` | `data/bench_newton.json`, `logs/continuation_factor.log` | (in bench_newton), 6 s |
| Sec. III C | the slowest instances of Table S1, step by step | `ideal/bench_newton_slow.py` | `logs/bench_newton_slow.log` | 1 s |
| Sec. IV A | median squeezing at the unbounded optimum 15 dB (m = 1) and 32 dB (m = 50) | `ideal/bench_newton.py` | `data/bench_newton.json` (row "squeezing" of Table S1) | (in bench_newton) |
| Sec. IV A | the sources of Fig. 4 need 12.8 to 20 dB at their unbounded optima | `bounded/bounded_qst.py`, printed by `figures/fig_bounded.py` | `data/bounded_qst.jsonl.gz`, `logs/fig_bounded.log` | 30 s, 2 s |
| Sec. IV C, Fig. 4 | a 10 dB bound keeps 40 to 75 % (two heralding modes), a few percent for (5,5,5) | `bounded/bounded_qst.py`, printed by `figures/fig_bounded.py` | `data/bounded_qst.jsonl.gz`, `logs/fig_bounded.log` | 30 s, 2 s |
| Sec. IV C, Suppl. Sec. S3, Fig. S2 | median p_S^max(μ)/p_S^max at 10 dB: 0.15 (m = 2) to 1.4×10⁻⁸ (m = 12); degenerate optima in 27 to 87 % (real) and up to 38 % (complex); medians of 18.0 and 25.3 dB; 16 % and 4 % of the photons | `bounded/bounded_ensembles.py`, `bounded/bounded_summary.py`, table `tab:bounded-dB` | `data/bounded_{complex,real}_m*.jsonl.gz`, `data/bounded_summary.json` | 1–7 min per file |
| Suppl. Sec. S3 | 15 dB keeps ≥ 98.9 %, 10 dB 42–73 %, 6 dB 2–12 % (Fig. 4 sources; the log gives 98.91–100, 41.74–72.90 and 1.70–12.49 %, which arXiv v1 rounds to ≥ 99 % and 2–13 %); 10 dB lowers p_S^max = 0.0132 to 0.0079 with 1.03 photons per heralding mode | `figures/fig_bounded.py`, `bounded/worked_example_10dB.py` | `logs/fig_bounded.log`, `logs/worked_example_10dB.log` | 2 s each |
| Suppl. Sec. S3 | barrier method: suboptimality against (m+1)/τ; d ln p_S^max/d ln μ = tr Ξ | `bounded/capped_gap.py`, `bounded/capped_envelope.py` | `logs/capped_gap.log`, `logs/capped_envelope.log`, `data/capped_envelope.json` | 2 s, 6 s |
| Suppl. Sec. S3 (equality bound) | two maxima on the boundary for s₁ = −0.3427, s₂ = 0.5129, ν₁₂ = −1.5773, pattern (1, 3), μ = 0.9639 (17.4 dB), heights differing by 5.6 %, unbounded optimum at 12.1 dB | `bounded/bounded_equality.py` | `logs/bounded_equality.log` | 3 s |
| Sec. V A, Eq. (23) | Fock state from a split two-mode squeezed vacuum: p_S^max, Σ*, the factor e/√(2π) = 1.08, the power n^{−(m+1)/2} | `scaling/fock_multimode.py` | `logs/fock_multimode.log` | 1 s |
| Sec. V A, Fig. 5 | the slope differs from (m+1)/2 by up to 0.5 at moderate n | `figures/fig_scaling.py` | `logs/fig_scaling.log` | 30 s |
| Sec. V A, Suppl. Sec. S1 | photon-added coherent states: n^{−3/4} law with its prefactor; ratio to the estimate 0.947 (n = 8) and 0.998 (n = 10⁴) | `scaling/trials_displaced.py` | `logs/trials_displaced.log` | 1 s |
| Suppl. Sec. S1 | one heralding mode (X* = n/(n+1), n/(2n+1)), the factors 1.08 and 1.17, rates 1.52 to 1.56 ln(1/μ) for s₁ = 1; the (4,3) source with p(4,3) = 1.4×10⁻⁵ and p_S^max = 1.8×10⁻³ times the estimate; N!/(N+1)^{N+1} for m = N | `scaling/analytic_numbers.py` | `logs/analytic_numbers.log` | 15 s |
| Sec. V B, Suppl. Sec. S1 | random sources: rates 1.4 to 2 (1.40 to 1.97) times ln(1/μ) | `scaling/trials_bounded.py`, `scaling/trials_summary.py`, `scaling/analytic_numbers.py`, table `tab:rates` | `data/trials_bounded.jsonl.gz`, `data/trials_summary.json`, `logs/trials_summary.log` | 4.5 min, 1 s |
| App. D, Suppl. Sec. S1 | the bounds of Prop. 3 against all stored bounded optima; the target-aware bound within 0.07 ln(1/μ) of the fitted rates; the bound for n_j = 1, m = N | `scaling/trials_bounds.py` | `data/trials_bounds.json`, `logs/trials_bounds.log` | 3 s |
| Sec. V B, App. D | displacement under a bound: ln p_S^max from −33.2 to −4.8 for b₁ = 3 at 10 dB and n = 80; the factor n^{−1/4} e^{2\|b₁\|√n} | `scaling/pacs_bounded.py` | `logs/pacs_bounded.log` | 1 s |
| Sec. VI C, Thm. 2 | one heralding mode under loss and dark counts: a single maximum (300 random instances) | `detection/detection_onemode.py` | `logs/detection_onemode.log` | 3.5 min |
| Sec. VI D, Fig. 6, Suppl. Sec. S4 | η = 0.279, 0.355, 0.3654, η_c = 0.367 (0.32 without the bound), 14.5 against 8.9 photons | `detection/detection_profiles.py` | `data/detection_profiles.json`, `logs/detection_profiles.log` | 15 s |
| Sec. VI D, Suppl. Sec. S4, Fig. S3 | η_c up to 0.91 (s = −0.8, ν₁₂ = 16, (24, 24)), above 0.90 at 11 to 16 dB; peaks between 9 and 17 dB; gain 30 % at η = 0.8 with p_S = 6.9×10⁻⁶ (printed by `detection_etac_table.py`) | `detection/detection_etac.py`, `detection/detection_etac_summary.py`, `detection/detection_etac_gain.py`, `detection/detection_etac_table.py` | `data/detection_etac.jsonl.gz`, `data/detection_etac_summary.json`, `data/detection_etac_gain_eta*.jsonl.gz`, `logs/detection_etac_table.log`, `tables/detection_etac_table.tex` | 1 h, 1 s, 2.5 min each, 1 s |
| Sec. VI D, Suppl. Sec. S4, Table S2 | 540 symmetric sources: several maxima for 189, up to η = 0.95 (3 dB), < 1 % above η = 0.9; perturbed sources; random sources (73 of 46 500 cases, 8 real sources; 1 of 720 with m = 3); Fiurášek (2026) sources (no several maxima, at most 5.7 % gain); no maximum only for bounds ≤ 3 dB and dark counts ≥ 0.01 | `detection/detection_symmetric.py`, `detection_targeted.py`, `detection_random.py`, `detection_qst.py`, `detection_m3.py`, `detection_summary.py` | `data/detection_*.jsonl.gz`, `data/detection_summary.json` | 2 × 3.5 h, 9 min, 50 + 40 min, 20 + 14 min, 10 + 17 min, 15 s |
| Sec. VI D, Suppl. Sec. S4, Fig. S4 | starting point (n − d)/η: within a median of 4×10⁻⁵ and at most 1.1 % of the best p_S; the naive optimum loses a median of 1.4 % and up to 20 % | `detection/detection_heuristic.py`, `figures/fig_heuristic.py` | `data/detection_heuristic_m2_s31.jsonl.gz`, `logs/fig_heuristic.log` | 2 min, 2 s |
| Suppl. Sec. S4 (checks of the search) | evaluator accuracy (60 digits), derivatives, finer grids, three-mode validation, 60-digit confirmation of the maxima, squeezing at the maxima | `detection/detection_validate.py`, `detection_accuracy.py`, `detection_derivatives.py`, `detection_search_checks.py`, `detection_m3_validate*.py`, `detection_verify_multimax.py`, `detection_squeezing_at_maxima.py` | `logs/detection_*.log`, `data/detection_accuracy.json`, `data/detection_verify_multimax.json`, `data/detection_m3_validate.json`, `data/detection_search_checks_*.jsonl.gz`, `data/detection_squeezing_at_maxima.jsonl.gz` | 1 s to 7 min each |
| Sec. VI E, Fig. 7, Suppl. Sec. S4 | F = 0.815 at η = 0.95 and the factors 21 and 1350 for F ≥ 0.9, 0.95; F = 0.958 at η = 0.99 and the factors 26 and 1390 for F ≥ 0.98, 0.99; the constrained optimum lies on the line of uniform damping | `detection/detection_rate_fidelity.py` | `data/detection_rate_fidelity.json`, `logs/detection_rate_fidelity.log` | 6 min |
| App. E | several accepted patterns: two maxima at θ = (−2.412, −0.433) with p_S = 0.0109 | `detection/detection_patterns.py` | `logs/detection_patterns.log` | 20 s |
| Suppl. Sec. S5, Table S3 | several signal modes, checks T1–T6: moments against Fock space and exponential tilting; Σ ≻ 0 under connectivity; W_k > 0 and a unique optimum from 30 starts for S = 2, 3 and m = 2, 3, 5; no maximum without direct coupling; σ_max(A) → σ_max(B_ss), convexity of ln σ_max, heralding weight at an active bound; the example σ_max(A) = σ_max(B_ss) = 0.5 for X₁ ≤ 0.1 (T4b); Thm. 2 and Prop. 5 under loss; the Gaussian estimate for (n, n) | `signal/multisignal_checks.py` | `logs/multisignal_checks.log` | 55 s |
| Suppl. Sec. S5 | p_S^max for the patterns (n, n), S = m = 2, keeps the n^{−(m+1)/2} scaling: local exponents 1.50 to 1.53 at n = 64 to 128 (checked against Fock space and 40-digit arithmetic) | `signal/multisignal_scaling.py` | `logs/multisignal_scaling.log` | 7 s |
| Suppl. Sec. S5, Prop. 5 | nearly ideal detectors with S = 2: the Hessian of ln p_S is negative definite between the ideal and the lossy optimum (η = 0.9, 0.99) | `signal/multisignal_t5b.py` | `logs/multisignal_t5b.log` | 8 s |
| Suppl. Sec. S5 | S = m = 2 without a signal–signal block: a unique optimum for 200 random sources, and the Bell-state source of Fiurášek (2026), Sec. 6 (not quoted in the paper); the removal of a nonzero signal–signal block, from a draft of Suppl. Sec. S5 (not stated in the arXiv version) | `signal/multimode_signal.py` | `logs/multimode_signal.log` | 5 s |
| Suppl. Sec. S6 | no direct coupling: the supremum 1/64 approached but not attained, Newton's method drifts along −ℓ | `ideal/chain_supremum.py` | `logs/chain_supremum.log` | 1 s |
| Secs. II–III, Apps. A–B | the identities of the paper against Fock-space constructions and finite differences | `checks/verify.py`, `checks/displacement_checks.py` | `logs/verify.log`, `logs/displacement_checks.log` | 3 min, 1 s |
| Sec. IV, Fig. 4 | the 24 configurations of Fiurášek (2026), Table 1, reproduced by Newton's method | `checks/qst_verify.py` | `logs/qst_verify.log` | 1 s |

### Applications to published schemes

These computations are not in arXiv:2611.36011v1. They apply the method to sources from the literature and are
prepared for the journal version of the paper. Every script builds the published source from the parameters stated in the reference, reproduces the published success
probability where one is given, and then optimizes the damping. All probabilities are those of the lossless source
with ideal photon-number-resolving detectors unless the row says otherwise.

| scheme | result | script | output | time |
| --- | --- | --- | --- | --- |
| Erkılıç et al., npj Quantum Inf. 12, 157 (2026): iterated amplifier scheme, six and seven rounds with one photon per round | their probabilities 1.55×10⁻⁴ and 5.5×10⁻⁵ reproduced (1.559×10⁻⁴, 5.609×10⁻⁵); every damped source is again a chain with other amplifier gains and seed; at the squeezing of the design (9.25 and 10.18 dB) the optimum has equal couplings, the same seed and gains that decrease along the chain, and p_S grows by a factor of 1.14 and 1.23 (the same factors for detectors of equal efficiency, which then herald the same mixed state); a bound of 12 dB gives 3.3 and 2.6, the unbounded optimum 5.0 and 4.7 at 16.4 and 17.1 dB | `applications/erkilic_chain.py` | `data/applications_erkilic_chain.json` (gain against the squeezing bound, from the squeezing of the design and then in steps of 0.1 dB), `logs/erkilic_chain.log` | 4 s |
| Turek, Sun and Yao, arXiv:2605.23617, Table V: amplifier with a heralded Fock-state idler | the eight values of P_Fock P_sv reproduced within 1 %; gains between 3.2 and 2.3×10⁵, of which 3 to 1.2×10⁴ come from the pump of the Fock-state source alone and up to 19 from the joint optimization; the largest squeezing falls from 14.7 dB to between 8.3 and 14.5 dB | `applications/turek_opa.py` | `data/applications_turek_opa.json`, `logs/turek_opa.log` | 1 s |
| the same sources with detectors of efficiency 0.99, 0.98, 0.95 and 0.90 | largest p_S at the fidelity of the published source: factors between 2.3 and 8×10³ (2.7 to 8×10³ at efficiency 0.9); largest fidelity at the published p_S, for example 0.75 → 0.95 for (m, n) = (4, 1) at efficiency 0.95 | `applications/turek_opa_lossy.py` | `data/applications_turek_opa_lossy.json`, `logs/turek_opa_lossy.log` | 15 s |
| Larsen et al., Nature 642, 587 (2025), and Aghaee Rad et al., Nature 638, 912 (2025): sources limited by the available squeezing | the designs are optimal at their squeezing (gain 1.000 for the patterns (3,3,3) and (4,4,4) at 10 dB and for the two-mode cell at 6 dB); a bound of 12 dB would give a factor of 1.46 for (3,3,3), the unbounded optimum 1.53 at 13.2 dB; the two-mode cell gains 1.55 at 10.6 dB | `applications/squeezing_limited.py` | `data/applications_squeezing_limited.json` (gain against the squeezing bound in steps of 0.1 dB), `logs/squeezing_limited.log` | 5 s |
| Hanamura et al., Phys. Rev. X 16, 021034 (2026): numerically optimized generators | starting from their "Reduced" generators, Newton's method gives 4.59, 3.84 and 7.44 % and 1.455×10⁻⁴ in 4 to 7 steps and about 1 ms, within 1 % of the success probabilities of their "Final" generators rebuilt from the printed parameters; on the Final generators it returns a gain of 1.0000 | `applications/hanamura_generators.py` (the times are machine dependent) | `logs/hanamura_generators.log` | 1 s |

The parameters taken from each reference are listed in the docstrings of the scripts.

`figures/fig_applications.py` (2 s) draws two figures from these data, with the plotted numbers in
`logs/fig_applications.log`: `figures/applications_fock_idler.pdf` (Turek, Sun and Yao: heralding probability, largest
squeezing and gain for the eight settings, with ideal and with lossy detectors) and
`figures/applications_chain_bound.pdf` (gain against the squeezing bound: the re-tuned chain of Erkılıç et al., and the
sources of Larsen et al. and Aghaee Rad et al.).

### Scans that take long

`sh reproduce.sh` reruns everything (about 13 hours on one core). The longest steps are the two parts of
`detection/detection_symmetric.py` (3.5 hours each; they can run in parallel), `detection/detection_etac.py`
(about 1 hour), `detection/detection_random.py` (50 and 40 min), `ideal/bench_newton.py` (40 min),
`detection/detection_qst.py loss` (20 min) and `detection/detection_m3.py random` (17 min). The smoke test reruns the
first items of each of them.

A full rerun on another machine (Apple M5 Pro, NumPy on Apple Accelerate, about 4.5 hours) reproduced every figure
pixel for pixel and every number quoted in the paper except one count. For one perturbed source of
`detection/detection_targeted.py` (key `-0.3|32.0|8|pat8-16|0.1|None`), the multi-start search there also finds a
second, distinct maximum (ln p_S = −6.680 against −6.322 at the best one), so the last column of Table S2 reads 1607
instead of 1606 for the perturbed sources. Rerunning that case on Linux with OpenBLAS gives the stored result, a single
maximum. The other differences are at the level of the solver tolerances: η_c from the bisection (up to 1.3·10⁻⁴
relative), finite-difference derivatives and curvatures, eigenvalues at the optimum (up to 3·10⁻⁵ relative), Newton
step counts, and three records in which only one of two mirror-image maxima of equal height is found. The first items
of every scan, which the smoke test compares, agree within 10⁻⁶ on both machines.

## AI assistance

Parts of the code and documentation in this repository were written with the help of AI coding assistants (Anthropic's Claude). The authors designed the computations, reviewed the code and checked the results, including against the independent brute-force checks in `verify.py`. The authors take full responsibility for the code and the data.

## License

The code and data in this repository are released under the MIT License (see `LICENSE`). If you use them, please
cite the paper above.
