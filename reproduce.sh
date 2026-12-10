#!/bin/sh
# Recompute every data file, table, log and figure of arXiv:2611.36011 from the scripts, single-threaded (about 13 hours
# on one core, of which 7 hours are the two parts of detection_symmetric.py, which can run in parallel).
# Run from the repository root after `pip install -e .`:   sh reproduce.sh        (everything)
#                                                           sh reproduce.sh --quick (the smoke test, about 6 minutes)
#
# Scans write data/name.jsonl; the stored copies are data/name.jsonl.gz.  Scans append to their output and skip the
# records already present, so an interrupted run can be restarted.  The summary and figure scripts read data/name.jsonl
# if it exists and data/name.jsonl.gz otherwise.  The console output of every step is appended to reproduce.log;
# scripts whose printed output is a result write it to logs/name.log.  Set PYTHON to choose the interpreter.
set -e
PY=${PYTHON:-python3}
if [ "$1" = "--quick" ]; then exec "$PY" scripts/checks/smoke_test.py; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
step() { echo "== $*" | tee -a reproduce.log; "$PY" "$@" >> reproduce.log 2>&1; }
logged() { log=logs/$1; shift; echo "== $* > $log" | tee -a reproduce.log; "$PY" "$@" > "$log" 2>&1; }

# Identities of Secs. II-III and Appendices A-B against Fock-space constructions (3 min)
logged verify.log scripts/checks/verify.py
logged displacement_checks.log scripts/checks/displacement_checks.py
logged qst_verify.log scripts/checks/qst_verify.py

# Ideal detection and Newton's method: Sec. III C, Suppl. Secs. S2 and S6, Table S1 (70 min; run
# bench_newton_timing.py on an otherwise idle machine)
logged bench_newton.log scripts/ideal/bench_newton.py all
logged bench_newton_first.log scripts/ideal/bench_newton.py first
logged bench_newton_timing.log scripts/ideal/bench_newton_timing.py
logged bench_newton_residual.log scripts/ideal/bench_newton_residual.py
logged bench_newton_slow.log scripts/ideal/bench_newton_slow.py
logged continuation_factor.log scripts/ideal/continuation_factor.py
logged chain_supremum.log scripts/ideal/chain_supremum.py

# Several signal modes: Suppl. Sec. S5, Table S3 (1.5 min)
logged multimode_signal.log scripts/signal/multimode_signal.py
logged multisignal_checks.log scripts/signal/multisignal_checks.py
logged multisignal_scaling.log scripts/signal/multisignal_scaling.py
logged multisignal_t5b.log scripts/signal/multisignal_t5b.py

# Bounded squeezing: Sec. IV, Fig. 4, Appendix C, Suppl. Sec. S3, Fig. S2 (30 min)
step scripts/bounded/bounded_qst.py
for kind in complex real; do
    step scripts/bounded/bounded_ensembles.py $kind 2 200
    step scripts/bounded/bounded_ensembles.py $kind 3 200
    step scripts/bounded/bounded_ensembles.py $kind 5 200
    step scripts/bounded/bounded_ensembles.py $kind 8 100
    step scripts/bounded/bounded_ensembles.py $kind 12 60
done
step scripts/bounded/bounded_summary.py
logged capped_envelope.log scripts/bounded/capped_envelope.py
logged capped_gap.log scripts/bounded/capped_gap.py
logged bounded_equality.log scripts/bounded/bounded_equality.py
logged worked_example_10dB.log scripts/bounded/worked_example_10dB.py

# Photon-number scaling: Sec. V, Fig. 5, Appendix D, Suppl. Sec. S1 (10 min)
logged fock_multimode.log scripts/scaling/fock_multimode.py
step scripts/scaling/trials_bounded.py
logged trials_summary.log scripts/scaling/trials_summary.py
logged trials_bounds.log scripts/scaling/trials_bounds.py
logged trials_displaced.log scripts/scaling/trials_displaced.py
logged pacs_bounded.log scripts/scaling/pacs_bounded.py

# Imperfect detection: Sec. VI, Figs. 6 and 7, Appendix E, Suppl. Sec. S4, Figs. S3 and S4, Table S2 (about 10 hours)
logged detection_validate.log scripts/detection/detection_validate.py
step scripts/detection/detection_accuracy.py
logged detection_derivatives.log scripts/detection/detection_derivatives.py
logged detection_onemode.log scripts/detection/detection_onemode.py
logged detection_patterns.log scripts/detection/detection_patterns.py
logged detection_profiles.log scripts/detection/detection_profiles.py
step scripts/detection/detection_verify_multimax.py
step scripts/detection/detection_etac.py
step scripts/detection/detection_etac_summary.py
logged detection_etac_gain_eta0.5.log scripts/detection/detection_etac_gain.py 0.5
logged detection_etac_gain_eta0.8.log scripts/detection/detection_etac_gain.py 0.8
logged detection_etac_table.log scripts/detection/detection_etac_table.py
logged detection_search_checks_ideal.log scripts/detection/detection_search_checks.py ideal
logged detection_search_checks_fine.log scripts/detection/detection_search_checks.py fine
step scripts/detection/detection_qst.py loss
step scripts/detection/detection_qst.py dark
step scripts/detection/detection_targeted.py
step scripts/detection/detection_random.py loss 300 11
step scripts/detection/detection_random.py dark 300 12
step scripts/detection/detection_symmetric.py 0 2
step scripts/detection/detection_symmetric.py 1 2
step scripts/detection/detection_m3.py qst
step scripts/detection/detection_m3.py random 60 13
logged detection_m3_validate.log scripts/detection/detection_m3_validate.py
logged detection_m3_validate_grid.log scripts/detection/detection_m3_validate_grid.py
logged detection_m3_validate_boundary.log scripts/detection/detection_m3_validate_boundary.py
step scripts/detection/detection_heuristic.py 200 31
logged detection_fidelity_qst.log scripts/detection/detection_fidelity_qst.py
logged detection_rate_fidelity.log scripts/detection/detection_rate_fidelity.py
step scripts/detection/detection_summary.py
logged detection_squeezing_at_maxima.log scripts/detection/detection_squeezing_at_maxima.py

# Applications to published schemes (not in arXiv v1; 20 s)
logged erkilic_chain.log scripts/applications/erkilic_chain.py
logged turek_opa.log scripts/applications/turek_opa.py
logged turek_opa_lossy.log scripts/applications/turek_opa_lossy.py
logged squeezing_limited.log scripts/applications/squeezing_limited.py
logged hanamura_generators.log scripts/applications/hanamura_generators.py

# Numbers from closed forms and stored data, and the tables of the Supplemental Material
logged analytic_numbers.log scripts/scaling/analytic_numbers.py
logged supplement_tables.log scripts/tables/supplement_tables.py

# Figures 1-7 and S1-S4 (Figure 1 only if pdflatex is installed)
sh make_figures.sh
echo "== done" | tee -a reproduce.log
