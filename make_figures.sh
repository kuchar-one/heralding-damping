#!/bin/sh
# Regenerate Figures 2-7 of arXiv:2611.36011 and Figures S1-S4 of its Supplemental Material in figures/ from the data
# stored in data/ (about 1.5 minutes on one core), with their logs in logs/, the two figures of the applications to
# published schemes (journal version), and Figure 1 from its TikZ source if pdflatex is installed.  Run from the repository root after `pip install -e .`; set PYTHON to choose the interpreter.
# The data themselves are recomputed by reproduce.sh (about 13 hours); sh reproduce.sh --quick runs the smoke test.
set -e
PY=${PYTHON:-python3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
"$PY" scripts/figures/fig_tilting.py > logs/fig_tilting.log        # Fig. 2
"$PY" scripts/figures/fig_landscape.py > logs/fig_landscape.log    # Fig. 3
"$PY" scripts/figures/fig_bounded.py > logs/fig_bounded.log        # Figs. 4 and S2
"$PY" scripts/figures/fig_scaling.py > logs/fig_scaling.log        # Fig. 5
"$PY" scripts/figures/fig_detection.py                             # Figs. 6, 7 and S3
"$PY" scripts/figures/fig_shapes.py > logs/fig_shapes.log          # Fig. S1
"$PY" scripts/figures/fig_heuristic.py > logs/fig_heuristic.log    # Fig. S4
"$PY" scripts/figures/fig_applications.py > logs/fig_applications.log    # applications to published schemes (two figures)
if command -v pdflatex > /dev/null; then                                                  # Fig. 1 (TikZ, standalone class)
    (cd figures && pdflatex -interaction=batchmode schematic.tex > /dev/null) || echo "Fig. 1 not rebuilt: pdflatex failed (see figures/schematic.log)"
fi
echo "figures written to figures/"
