"""60-digit confirmation of representative multi-maximum cases found by the grid search: values at the maxima and at
the symmetric pass point, and a feasible-neighborhood test (72 directions at radius 1e-3 inside Omega_mu)."""
import sys, os, json
import numpy as np

from detection_validate import lnp_mp
from heralding_damping.detection_common import analyze, mu_from_dB, symmetric_axis_max
from heralding_damping import maxfind2 as MF, lossy_nb as L
from heralding_damping import eq2_matrix
from heralding_damping.data_io import output_path
cases = [(-0.8, 3.0, 4, 0.3, 10), (-0.8, 3.0, 4, 0.3, None), (-0.8, 3.0, 8, 0.55, 10), (-0.8, 16.0, 24, 0.85, 9), (-0.8, 3.0, 16, 0.05, None)]
out = []
for s, nu, nn, eta, dB in cases:
    B = eq2_matrix([s, s], {(0, 1): nu}).real
    mu = mu_from_dB(dB)
    rec = analyze(B, (nn, nn), eta, 0.0, dB, symmetric=True)
    P = MF.Problem(B, (nn, nn), eta, 0.0, mu)
    cap = mu if dB is not None else 1.0
    res = dict(case=[s, nu, nn, eta, dB], n_max=rec["n_max"], maxima=[])
    for q in rec["maxima"]:
        th = np.array(q["theta"])
        fmp = lnp_mp(B, list(th), (nn, nn), eta, 0.0)
        worst = -np.inf; nfeas = 0
        for phi in np.linspace(0, 2 * np.pi, 72, endpoint=False):
            t2 = th + 1e-3 * np.array([np.cos(phi), np.sin(phi)])
            if L.smax(B, t2) <= cap:
                nfeas += 1
                worst = max(worst, lnp_mp(B, list(t2), (nn, nn), eta, 0.0) - fmp)
        res["maxima"].append(dict(theta=list(th), lnp_float=q["lnp"], lnp_mp=fmp, kind=q["kind"], corner=q["corner"], dB=q["dB"],
                                  feasible_neighbours=nfeas, max_neighbour_minus_max=worst))
    val, depth = symmetric_axis_max(P)
    thp = np.array([P.s_mu1(0.0) - depth] * 2)
    res["axis_point"] = dict(theta=list(thp), lnp_float=val, lnp_mp=lnp_mp(B, list(thp), (nn, nn), eta, 0.0))
    out.append(res)
    print(json.dumps(res), flush=True)
json.dump(out, open(output_path("data/detection_verify_multimax.json"), "w"), indent=1)
