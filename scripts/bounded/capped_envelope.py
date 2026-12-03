"""d ln p_S^max / d ln mu (central finite differences) against the KKT multiplier xi = tr Xi, for nondegenerate and
degenerate capped optima taken from the benchmark instances (10 dB)."""
import json
import numpy as np
from heralding_damping.capped_tools import *
from heralding_damping.data_io import output_path
mu0 = mu_from_dB(10.0)
out = []
for kind, m, want_deg, count in (("real", 3, True, 4), ("complex", 5, True, 4), ("complex", 3, False, 3), ("real", 5, False, 3)):
    rng = np.random.default_rng(20260917 + 100 * m + (0 if kind == "complex" else 1))
    insts = [random_instance(rng, m, kind) for _ in range(100)]
    found = 0
    for idx, (B, n) in enumerate(insts):
        th, info = maximize_capped(B, n, mu0, gap=1e-11, t_max=1e11)
        k = kkt_fit(B, th, n, mu0)
        if k["degenerate"] != want_deg:
            continue
        h = 1e-4
        vals = []
        for sgn in (+1, -1):
            mu = mu0 * np.exp(sgn * h)
            th2, _ = maximize_capped(B, n, mu, gap=1e-11, t_max=1e11)
            vals.append(log_pS(B, n, th2))
        fd = (vals[0] - vals[1]) / (2 * h)
        rec = dict(kind=kind, m=m, index=idx, degenerate=k["degenerate"], trXi=k["xi"], fd=float(fd), rel_diff=float(abs(fd - k["xi"]) / abs(k["xi"])))
        out.append(rec); print(rec, flush=True)
        found += 1
        if found == count:
            break
print("max relative difference", max(r["rel_diff"] for r in out))
json.dump(out, open(output_path("data/capped_envelope.json"), "w"), indent=1)
