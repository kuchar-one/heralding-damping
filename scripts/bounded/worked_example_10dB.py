"""Worked example of Sec. IV C and Suppl. Sec. S3: the best two-mode source of Fiurasek, Quantum Sci. Technol. 11, 035074 (2026) with the pattern (3,3), which heralds
(|0>+|2>+|4>+|6>)/2, at a 10 dB bound, and its fidelity with detectors of efficiency 0.95 at the bounded optimum and at
the unbounded maximum of p_S (ideal detection) and of the registered p_S (eta = 0.95)."""
import sys, os, json, numpy as np
from heralding_damping.data_io import read_jsonl, DATA
from heralding_damping import eq2_matrix, maximize, damped_matrix, sigma_max
from heralding_damping.fidelity_tools import fidelity
from heralding_damping.qst_configs import ROWS
n1, n2, nu, s1, s2, *_ = ROWS[2]
B = eq2_matrix([s1, s2], {(0, 1): nu}); n = (n1, n2)
print("source: s1 =", s1, " s2 =", s2, " nu12 =", nu, " pattern", n)
best = next(r for r in read_jsonl(os.path.join(DATA, "bounded_qst.jsonl")) if r["name"] == "qst2_2")
th_u = np.array(best["unbounded"]["theta"])
D = json.load(open(os.path.join(DATA, "detection_rate_fidelity.json")))
t95 = next(t for t in D["trade_off"] if abs(t["eta"] - 0.95) < 1e-9)
for dB in (None, 12.0, 10.0):
    if dB is None:
        th, label = th_u, "unbounded optimum (ideal detection)"
    else:
        b = next(b for b in best["bounds"] if b["dB"] == dB); th, label = np.array(b["theta"]), f"{dB:g} dB optimum (ideal detection)"
        print(f"{dB:g} dB optimum: mean photon numbers of the heralding modes {np.round(b['means'], 4)} (pattern {n})")
    A = damped_matrix(B, th)[0]; sm = sigma_max(A)
    F1, p1 = fidelity(B, th, n, 1.0)
    F95, p95 = fidelity(B, th, n, 0.95)
    print(f"{label}: theta = {np.round(th, 4)}, X = {np.round(np.exp(th), 4)}, squeezing {10*np.log10((1+sm)/(1-sm)):.2f} dB,"
          f" p_S (ideal) = {p1:.4e}, at eta = 0.95: registered p_S = {p95:.4e}, F = {F95:.4f}")
print(f"check against Fig. 7: eta = 0.95, maximum of the registered p_S: F = {t95['F_star']:.4f}, p = {t95['p_star']:.4e};"
      f" stored ideal-detection optimum: F = {t95['F_at_ideal']:.4f}, p = {t95['p_at_ideal']:.4e}")
