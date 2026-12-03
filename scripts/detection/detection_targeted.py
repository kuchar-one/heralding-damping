"""Targeted search near the known two-maxima region: sources of the eta_c table with asymmetric perturbations s2 = s1 + eps and
asymmetric patterns, complex phases, every bound."""
import sys, os, itertools
import numpy as np
from heralding_damping.detection_common import analyze, run_jsonl
from heralding_damping.data_io import output_path
from heralding_damping import eq2_matrix
rows = [(-0.8, 3.0), (-0.8, 8.0), (-0.5, 16.0), (-0.3, 32.0)]
etas = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
dBs = [None, 6, 8, 10, 12, 14, 16, 18, 20, 25, 30]
items = []
for (s, nu), nn in itertools.product(rows, [2, 8]):
    variants = []
    for eps in (0.05, 0.2, 0.5):
        variants.append((f"eps{eps}", [s, s + eps], nu, (nn, nn)))
    for pat in ((nn, nn + 1), (nn, 2 * nn)):
        variants.append((f"pat{pat[0]}-{pat[1]}", [s, s], nu, pat))
    for ph in (0.1, 0.5):
        variants.append((f"phase{ph}", [s * np.exp(1j * ph), s * np.exp(1j * ph)], nu, (nn, nn)))
    for name, sv, nuv, pat in variants:
        B = eq2_matrix(sv, {(0, 1): nuv})
        if np.max(np.abs(B.imag)) == 0:
            B = B.real
        for eta, dB in itertools.product(etas, dBs):
            items.append((f"{s}|{nu}|{nn}|{name}|{eta}|{dB}", (B, pat, eta, 0.0, dB, name, s, nu)))
out = output_path("data/detection_targeted.jsonl")
def fn(B, n, eta, delta, dB, name, s, nu):
    rec = analyze(B, n, eta, delta, dB); rec["variant"] = name; rec["s"] = s; rec["nu"] = nu
    return rec
run_jsonl(out, items, fn)
print("done")
