"""Small rate-fidelity check for the configurations of
Fiurasek, Quantum Sci. Technol. 11, 035074 (2026): fidelity of the heralded state with the target and
heralding probability, at the ideal-detection optimum and at the lossy optimum (global maximum), for bounds 10, 12,
15 dB and unbounded, and efficiencies 0.8 ... 0.99.  One configuration of each physically distinct class: the 24 rows
of qst_configs.ROWS contain complex-conjugate pairs and, for the pattern (3,3), mode-exchanged copies, which have
identical p_S and fidelity; DISTINCT lists one row of each of the 14 classes."""
import sys, os, json
import numpy as np, math
from heralding_damping.data_io import output_path, limit


from heralding_damping.detection_common import analyze, mu_from_dB
from heralding_damping import eq2_matrix, maximize, maximize_capped, damped_matrix
from heralding_damping.qst_configs import ROWS
from heralding_damping import lossy_nb as L
from scipy.stats import binom
from heralding_damping.fidelity_tools import amplitudes_m2, fidelity

DISTINCT = [0, 2, 6, 8, 10, 11, 12, 14, 15, 17, 18, 20, 22, 23]   # {0,1,4,5}, {2,3}, {6,7}, {8,9}, 10, 11, {12,13}, 14, {15,16}, 17, {18,19}, {20,21}, 22, 23
out = output_path("data/detection_fidelity_qst.jsonl")
with open(out, "w") as fh:
    for ci in limit(DISTINCT):
        n1, n2, nu, s1, s2, *_ = ROWS[ci]
        B = eq2_matrix([s1, s2], {(0, 1): nu}); n = (n1, n2)
        for dB in (None, 15, 12, 10):
            mu = mu_from_dB(dB)
            th_i = maximize(B, np.array(n, float))[0] if dB is None else maximize_capped(B, np.array(n, float), mu)[0]
            for eta in (0.8, 0.9, 0.95, 0.98, 0.99):
                a = analyze(B, n, eta, 0.0, dB)
                th_l = np.array(a["maxima"][0]["theta"])
                Fi, pi = fidelity(B, th_i, n, eta); Fl, pl = fidelity(B, th_l, n, eta)
                Fi2, _ = fidelity(B, th_i, n, eta, K=90)
                rec = dict(cfg=ci, n=list(n), dB=dB, eta=eta, F_ideal=Fi, p_ideal=pi, F_lossy=Fl, p_lossy=pl, F_ideal_K90=Fi2, n_max=a["n_max"])
                fh.write(json.dumps(rec) + "\n"); fh.flush()
                print(ci, dB, eta, round(Fi, 4), round(Fl, 4), round(pl / pi, 4), round(Fi2 - Fi, 8), flush=True)
print("done")
