"""Size of the several maxima for the symmetric sources of Fig. S3 (Fig. S3(b); the first row of Table S2).

For every source and pattern of Fig. S3, every bound (none, 1..30 dB) and the efficiency given on the command line,
all local maxima are located (detection_common.analyze with the exact symmetry-axis test).  Stored per case: number of
maxima, ln p_S at the best maximum, at the best point on the symmetry axis and at the damping that is optimal for ideal
detection (with the same bound).  The relative gain of the best maximum over the symmetric point is
exp(lnp_best - lnp_axis) - 1.
Usage: python scripts/detection/detection_etac_gain.py 0.8   (output data/detection_etac_gain_eta0.8.jsonl)"""
import sys, os, itertools
import numpy as np
from heralding_damping.data_io import output_path
from heralding_damping.detection_common import analyze, run_jsonl, mu_from_dB
from heralding_damping import eq2_matrix, maximize, maximize_capped
from heralding_damping import lossy_nb as L

eta = float(sys.argv[1])
rows = [(-0.8, 3.0), (-0.8, 8.0), (-0.8, 16.0), (-0.5, 16.0), (-0.5, 32.0), (-0.3, 32.0)]
dBs = [None] + list(range(1, 31))
items = []
for (s, nu), nn, dB in itertools.product(rows, [2, 8, 16, 24], dBs):
    items.append((f"{s}|{nu}|{nn}|{dB}|{eta}", (s, nu, nn, dB)))

def fn(s, nu, nn, dB):
    B = eq2_matrix([s, s], {(0, 1): nu}).real
    n = (nn, nn)
    rec = analyze(B, n, eta, 0.0, dB, symmetric=True)
    mu = mu_from_dB(dB)
    th_id = maximize(B, np.array(n, float))[0] if dB is None else maximize_capped(B, np.array(n, float), mu)[0]
    best = max(m["lnp"] for m in rec["maxima"]) if rec["maxima"] else None
    return dict(s=s, nu=nu, n=nn, dB=dB, eta=eta, n_max=rec["n_max"], lnp_best=best, lnp_axis=rec["axis_max"],
                axis_saddle=rec["axis_saddle"]["saddle"], lnp_ideal_damping=float(L.lnp(B, th_id, n, eta, 0.0, cap=1.0)),
                corner=any(m["corner"] for m in rec["maxima"]), dB_at_best=max(rec["maxima"], key=lambda m: m["lnp"])["dB"] if rec["maxima"] else None)

run_jsonl(output_path(f"data/detection_etac_gain_eta{eta}.jsonl"), items, fn)
print("done", eta)
